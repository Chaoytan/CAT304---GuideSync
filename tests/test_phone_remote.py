"""Phone remote: the web page, and what each button does in main.py (no camera or audio)."""
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

import cv2

import main
from src.navigation.lounge import LoungeRoute
from src.navigation.step_route import Step, StepRoute
from src.phone_remote import PhoneRemote
from src.tts import FakeEngine
from src.voice_guidance import PrintBackend, VoiceGuidance


class PageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.phone = PhoneRemote("lounge", port=0, host="127.0.0.1").start()
        self.addCleanup(self.phone.stop)

    def request(self, path: str, method: str = "GET"):
        url = f"http://127.0.0.1:{self.phone.port}{path}"
        with urllib.request.urlopen(urllib.request.Request(url, method=method), timeout=3) as reply:
            return reply.status, reply.read().decode()

    def test_page_and_press(self) -> None:
        status, page = self.request(self.phone.path)
        self.assertEqual(status, 200)
        self.assertNotIn("_HERE", page)
        for word in ("Confirm", "Left", "Right", "Repeat", "Mute"):
            self.assertIn(word, page)
        status, page = self.request(self.phone.path + "/buttons")
        self.assertEqual((status, page.count("<button ")), (200, 5))
        self.assertNotIn("_HERE", page)
        self.assertEqual(self.request(self.phone.path + "/confirm", "POST")[0], 204)
        self.assertEqual(self.phone.next_press(), "confirm")
        self.assertIsNone(self.phone.next_press())

    def test_wrong_code_or_button_is_refused(self) -> None:
        for path, method in (("/", "GET"), ("/wrong/confirm", "POST"), (self.phone.path + "/quit", "POST")):
            with self.subTest(path=path), self.assertRaises(urllib.error.HTTPError) as caught:
                self.request(path, method)
            self.assertEqual(caught.exception.code, 404)
            caught.exception.close()
        self.assertIsNone(self.phone.next_press())

    def test_double_tap_and_pile_up(self) -> None:
        self.phone.press("confirm")
        self.phone.press("confirm")
        self.assertEqual([self.phone.next_press(), self.phone.next_press()], ["confirm", None])
        for _ in range(10):
            self.phone.press("left")
            self.phone.press("right")
        self.assertEqual(sum(self.phone.next_press() is not None for _ in range(20)), 5)

    def test_only_useful_buttons_without_a_route(self) -> None:
        phone = PhoneRemote("none", port=0, host="127.0.0.1").start()
        self.addCleanup(phone.stop)
        for page in phone._pages.values():
            self.assertNotIn(b'"confirm":', page)
            self.assertIn(b'"repeat":', page)

    def test_qr_code_opens_the_page(self) -> None:
        # Slightly blurred, like a photo: OpenCV cannot read about 1 in 100 perfectly sharp codes.
        photo = cv2.GaussianBlur(self.phone.qr_picture(), (5, 5), 0)
        text, _, _ = cv2.QRCodeDetector().detectAndDecode(photo)
        self.assertEqual(text, self.phone.url)


class ButtonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.phone = PhoneRemote("lounge", port=0, host="127.0.0.1").start()
        self.addCleanup(self.phone.stop)
        self.backend = PrintBackend()
        self.voice = VoiceGuidance(lambda: self.backend, min_gap=0).start()
        self.addCleanup(self.voice.stop)
        self.route = LoungeRoute()

    def press(self, button: str, seen=(), too_far=False) -> list[str]:
        """Show markers, press one button, and return what is newly spoken."""
        checkpoint = self.route.observe(seen)
        checkpoint["too_far"] = too_far
        already = len(self.backend.spoken)
        self.phone._last = ("", 0.0)  # as if the wearer waited since the last press
        self.phone.press(button)
        self.checkpoint = main._handle_phone(self.phone, self.voice, self.route, checkpoint, "lounge")
        self.assertTrue(self.voice.manager.wait_until_idle(2))
        return self.backend.spoken[already:]

    def test_a_junction_with_a_centre_path(self) -> None:
        self.route = StepRoute([Step("Start", "", (20, 30), "Choose.", None), Step("Ahead", "centre", (), None, "Go on."),
                                Step("Right", "right", (), None, "Go right."), Step("End", "", (60,), "End.", None)])
        self.assertEqual(self.press("left", [20, 30]), ["There is no left path here."])
        self.assertEqual(self.press("confirm", [20, 30]), ["Tap again for centre."])
        self.assertEqual(self.press("right", [20, 30]), ["Go right."])  # a swipe still works after one tap
        self.route.reset()
        self.assertEqual(self.press("confirm", [20, 30]), ["Tap again for centre."])
        self.route.centre_tap_at -= main.CENTRE_TAP_S + 1
        self.assertEqual(self.press("confirm", [20, 30]), ["Tap again for centre."])  # the first tap was too long ago
        self.assertEqual(self.press("confirm", [20]), ["Cannot confirm yet. The checkpoint marker is not in view."])
        self.assertEqual(self.press("confirm", [20, 30]), ["Go on."])
        self.assertEqual(self.route.progress()[-1], ("End", "current"))

    def test_whole_right_branch_by_phone(self) -> None:
        self.assertEqual(self.press("confirm", [10]), [self.route.cues["entrance_confirmed"]])
        self.assertIsNone(self.checkpoint)
        self.assertEqual(self.press("confirm", [20, 30]), ["Choose left or right."])
        self.assertEqual(self.press("right", [20, 30]), [self.route.cues["right"]])
        self.assertEqual(self.press("confirm", [50]), [self.route.cues["turn_confirmed"]])
        self.assertEqual(self.press("left", [60]), ["Cannot choose now. The junction markers are not in view."])
        self.assertEqual(self.press("confirm", [60]), [self.route.cues["destination_confirmed"]])
        self.assertEqual(self.press("confirm", [60]), ["The route is already complete."])

    def test_confirm_without_the_marker_changes_nothing(self) -> None:
        for seen in ((), (40,)):
            self.assertEqual(self.press("confirm", seen),
                             ["Cannot confirm yet. The checkpoint marker is not in view."])
        self.assertEqual(self.route.state, "entrance")

    def test_far_marker_cannot_be_used(self) -> None:
        answer = ["Move closer. The marker is too far away."]
        self.assertEqual(self.press("confirm", [10], too_far=True), answer)
        self.assertEqual(self.route.state, "entrance")
        self.assertEqual(self.press("confirm", [10]), [self.route.cues["entrance_confirmed"]])
        self.assertEqual(self.press("left", [20, 30], too_far=True), answer)
        self.assertEqual(self.route.state, "choice")

    def test_repeat_gives_the_instruction_not_the_feedback(self) -> None:
        self.press("confirm", [10])
        self.press("confirm")  # "Cannot confirm yet."
        self.assertEqual(self.press("repeat"), [self.route.cues["entrance_confirmed"]])

    def test_while_muted_other_actions_only_say_muted(self) -> None:
        notice = "You are muted. Unmute to continue."
        self.assertEqual(self.press("mute"), ["Voice muted."])
        self.assertEqual(self.press("confirm", [10]), [notice])
        self.assertEqual(self.press("repeat"), [notice])
        self.assertEqual(self.route.state, "entrance")
        self.route.state = "choice"
        self.assertEqual(self.press("left", [20, 30]), [notice])
        self.assertEqual(self.route.state, "choice")
        self.assertEqual(self.press("mute"), ["Voice on."])
        self.assertEqual(self.press("left", [20, 30]), [self.route.cues["left"]])


class MutedNoticeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.voice = VoiceGuidance()
        self.engine = FakeEngine(duration=0.3)
        with mock.patch.object(self.voice, "_build_engine", return_value=self.engine):
            self.voice.start()
        self.addCleanup(self.voice.stop)
        self.voice.mute()

    def test_quick_presses_do_not_pile_up(self) -> None:
        for _ in range(5):
            self.voice.say_muted()
        self.assertTrue(self.voice.manager.wait_until_idle(3))
        self.assertEqual(len(self.engine.spoken), 1)

    def test_unmuting_stops_the_notice(self) -> None:
        self.voice.say_muted()
        while not self.voice.manager.latest_speech[1]:
            time.sleep(0.005)
        self.voice.unmute()
        self.assertTrue(self.voice.manager.wait_until_idle(3))
        self.assertEqual(self.engine.spoken, [])


if __name__ == "__main__":
    unittest.main()
