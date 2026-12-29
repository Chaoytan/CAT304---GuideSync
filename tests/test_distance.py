"""Distance to objects and markers, and markers before objects (no camera, YOLO or audio)."""
import time
import unittest

import cv2
import numpy as np

from src import config
from src.detection_types import Detection
from src.distance import MarkerDistance, mark_too_far, marker_distance_m, metres_phrase, object_distance
from src.navigation.direction_checkpoint import MarkerReader
from src.navigation.lounge import LoungeRoute
from src.tts import KIND_OBJECT, FakeEngine, Message, Priority, SpeechConfig, SpeechManager
from src.voice_guidance import PrintBackend, VoiceGuidance


def chair(height: float, zone: str = "centre", top: float = 100) -> Detection:
    return Detection(0, None, "chair", 0.9, (300, top, 350, top + height), zone)


class ObjectDistanceTests(unittest.TestCase):
    def words(self, name: str, box) -> str | None:
        known = object_distance(name, box)
        return known[1] if known else None

    def test_all_five_distances(self) -> None:
        for name, at_3_m in config.OBJECT_HEIGHT_AT_3_M.items():
            for metres, expected in ((0.6, "less than 1 metre"), (1, "about 1 metre"), (2, "about 2 metres"),
                                     (3, "about 3 metres"), (4, "more than 3 metres")):
                height = at_3_m * 3 / metres
                if height > 350:
                    continue  # taller than the picture, so it would be cut off
                with self.subTest(name=name, metres=metres):
                    self.assertEqual(self.words(name, (100, 5, 150, 5 + height)), expected)

    def test_backpack_lying_or_upright_is_the_same_distance(self) -> None:
        self.assertEqual(self.words("backpack", (100, 100, 161, 129)), "about 3 metres")
        self.assertEqual(self.words("backpack", (100, 100, 140, 149)), "about 3 metres")

    def test_cut_off_object_uses_the_nearer_estimate(self) -> None:
        # A person close by fills the width; the cut-off height alone would say 2 metres.
        self.assertEqual(self.words("person", (200, 0, 400, 200)), "less than 1 metre")
        self.assertEqual(self.words("chair", (200, 150, 420, 360)), "about 1 metre")

    def test_cut_off_object_is_never_called_far(self) -> None:
        self.assertIsNone(object_distance("chair", (100, 330, 150, 360)))
        self.assertIsNone(object_distance("backpack", (0, 100, 20, 140)))

    def test_unknown_class_or_box(self) -> None:
        self.assertIsNone(object_distance("car", (0, 50, 9, 300)))
        self.assertIsNone(object_distance("chair", None))
        self.assertIsNone(object_distance("chair", (0, 50, 9, 50)))


class SpokenObjectTests(unittest.TestCase):
    def say(self, detections, say_distance=True) -> list[str]:
        backend = PrintBackend()
        with VoiceGuidance(lambda: backend, min_gap=0, say_distance=say_distance) as voice:
            voice.speak(detections)
            self.assertTrue(voice.manager.wait_until_idle(2))
        return backend.spoken

    def test_wording(self) -> None:
        one, three, cut_off = chair(300, "left", 20), chair(115, "right"), chair(30, "right", top=330)
        for detections, expected in (
            ([one], "Chair, left of view, about 1 metre."),
            ([three], "Chair, right of view, about 3 metres."),
            ([cut_off], "Chair, right of view."),
            ([one, one], "Two chairs, left of view, about 1 metre."),
            ([three, one], "Two chairs, left and right of view, nearest about 1 metre."),
            ([three, cut_off], "Two chairs, right of view, one about 3 metres."),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(self.say(detections), [expected])

    def test_off_by_default(self) -> None:
        self.assertEqual(self.say([chair(150)], say_distance=False), ["Chair, centre of view."])


class MarkerDistanceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.now = 100.0
        self.distance = MarkerDistance(0.15, clock=lambda: self.now)

    def test_our_measured_widths_give_back_the_distance(self) -> None:
        for metres, widths in {1: (139, 141), 2: (68, 70), 3: (45, 47)}.items():
            for width in widths:
                self.assertAlmostEqual(marker_distance_m(width / 1920, 0.15), metres, delta=0.1)

    def test_phrases(self) -> None:
        for metres, expected in (
            (0.5, "less than 1 metre"), (0.76, "about 1 metre"), (0.9, "about 1 metre"), (1.6, "about 1.5 metres"),
            (2.1, "about 2 metres"), (3.2, "about 3 metres"), (4.0, "more than 3 metres"),
        ):
            self.assertEqual(metres_phrase(metres, step=0.5), expected)

    def picture(self, *markers) -> np.ndarray:
        """Draw (id, metres, x) markers with a 15 cm side on a 1080p picture."""
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_100)
        view = np.full((1080, 1920, 3), 255, np.uint8)
        for marker_id, metres, x in markers:
            size = round(924 * 0.15 / metres)
            view[400:400 + size, x:x + size] = cv2.aruco.generateImageMarker(dictionary, marker_id, size)[..., None]
        return view

    def event(self, route, *markers) -> dict:
        reader = MarkerReader("DICT_4X4_100")
        event = route.observe(reader.read(self.picture(*markers)))
        self.distance.update(event, reader.size_ratios)
        return event

    def test_distance_is_first_and_is_the_one_at_speaking_time(self) -> None:
        cue = LoungeRoute().cues["entrance"]
        waiting = self.event(LoungeRoute(), (10, 3, 900))
        self.event(LoungeRoute(), (10, 1.5, 900))  # the wearer walked on while it waited
        self.assertEqual(waiting["live_text"](), f"Marker about 1.5 metres away. {cue}")

    def test_next_update_is_only_the_distance(self) -> None:
        cue = LoungeRoute().cues["entrance"]
        self.event(LoungeRoute(), (10, 3, 900))["live_text"]()
        self.now += 7
        self.assertEqual(self.event(LoungeRoute(), (10, 1, 900))["live_text"](), "Marker about 1 metre away.")
        self.now += 16
        self.assertTrue(self.event(LoungeRoute(), (10, 1, 900))["live_text"]().endswith(cue))
        self.distance.reset()
        self.assertTrue(self.event(LoungeRoute(), (10, 1, 900))["live_text"]().endswith(cue))

    def test_old_distance_is_not_spoken(self) -> None:
        event = self.event(LoungeRoute(), (10, 3, 900))
        self.now += 1.5  # the marker went out of view while the cue waited
        self.assertEqual(event["live_text"](), LoungeRoute().cues["entrance"])

    def test_junction_uses_the_nearest_marker(self) -> None:
        route = LoungeRoute()
        route.state = "choice"
        event = self.event(route, (20, 2.5, 500), (30, 2, 1300))
        self.assertEqual(event["status"], "choice_visible")
        self.assertTrue(event["live_text"]().startswith("Marker about 2 metres away. First junction."))

    def test_no_marker_and_wrong_marker_add_no_words(self) -> None:
        self.assertNotIn("live_text", self.event(LoungeRoute()))
        wrong = self.event(LoungeRoute(), (60, 1, 900))
        self.assertNotIn("live_text", wrong)
        self.assertIn("distance_m", wrong)

    def test_repeat_gives_the_full_cue_without_the_old_distance(self) -> None:
        cue = LoungeRoute().cues["entrance"]
        backend = PrintBackend()
        with VoiceGuidance(lambda: backend, min_gap=0) as voice:
            voice.speak(self.event(LoungeRoute(), (10, 2, 900)))
            self.assertTrue(voice.manager.wait_until_idle(2))
            voice.repeat()
            self.assertTrue(voice.manager.wait_until_idle(2))
        self.assertEqual(backend.spoken, [f"Marker about 2 metres away. {cue}", cue])


class MarkerBeforeObjectTests(unittest.TestCase):
    """A route cue goes before every object, also a person, and stops an object sentence."""

    def spoken_after(self, first, *then) -> list[tuple[str, str]]:
        engine = FakeEngine(duration=0.3)
        with SpeechManager(engine, SpeechConfig()) as manager:
            manager.submit(first)
            deadline = time.monotonic() + 2
            while not manager.latest_speech[1] and time.monotonic() < deadline:
                time.sleep(0.005)
            for item in then:
                manager.submit(item)
            self.assertTrue(manager.wait_until_idle(5))
            return [(e["event"], e["text"]) for e in manager.get_log() if e["event"] in ("spoken", "interrupted")]

    def test_marker_stops_a_person_sentence(self) -> None:
        person = Message("Person.", priority=Priority.HIGH, key="obj:person", kind=KIND_OBJECT)
        self.assertEqual(self.spoken_after(person, LoungeRoute().observe([10])),
                         [("interrupted", "Person."), ("spoken", LoungeRoute().cues["entrance"])])

    def test_waiting_marker_goes_before_an_older_waiting_person(self) -> None:
        person = Message("Person.", priority=Priority.HIGH, key="obj:person", kind=KIND_OBJECT)
        notice = {"type": "system", "event": "started"}
        texts = [text for _, text in self.spoken_after(notice, person, LoungeRoute().observe([10]))]
        self.assertEqual(texts, ["GuideSync is ready.", LoungeRoute().cues["entrance"], "Person."])

    def test_marker_does_not_stop_a_camera_warning(self) -> None:
        warning = {"type": "system", "event": "camera_lost"}
        outcomes = [event for event, _ in self.spoken_after(warning, LoungeRoute().observe([10]))]
        self.assertEqual(outcomes, ["spoken", "spoken"])


class TooFarTests(unittest.TestCase):
    def check(self, status, metres, seen=(10,)):
        event = {"status": status, "seen": list(seen)}
        ratio = config.MARKER_FOCAL_RATIO * 0.15 / metres
        mark_too_far(event, {i: ratio for i in seen}, 0.15)
        return event["too_far"]

    def test_confirming_needs_about_two_metres(self):
        for metres, too_far in ((1, False), (2.04, False), (2.5, True), (10, True)):
            self.assertIs(self.check("expected_visible", metres), too_far, metres)
            self.assertIs(self.check("choice_visible", metres, (20, 30)), too_far, metres)

    def test_other_events_are_never_too_far(self):
        self.assertIs(self.check("out_of_order", 10), False)
        self.assertIs(self.check("not_visible", 10, ()), False)


if __name__ == "__main__":
    unittest.main()
