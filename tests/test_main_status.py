"""Camera loss/recovery and failure notices in main.py (no camera, YOLO or audio)."""
import argparse
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import main
from src.detection import PersistenceFilter
from src.detection_types import Detection
from src.navigation.direction_checkpoint import Route
from src.navigation.lounge import LoungeRoute
from src.voice_guidance import PrintBackend, VoiceGuidance

LOST = "Camera disconnected. Object announcements stopped."
RESTORED = "Camera reconnected."
STOPPED = "Object detection has stopped."
READY = "GuideSync is ready."


def chair() -> Detection:
    return Detection(0, time.monotonic(), "chair", 0.9, (1, 1, 50, 50), "left")


class StatusCase(unittest.TestCase):
    def setUp(self) -> None:
        self.backend = PrintBackend()
        self.voice = VoiceGuidance(lambda: self.backend, min_gap=0).start()
        self.addCleanup(self.voice.stop)

    def change(self, status: str, prev: str, **kwargs) -> None:
        main.handle_camera_status(status, prev, self.voice, **kwargs)
        self.assertTrue(self.voice.manager.wait_until_idle(2))


class CameraStatusTests(StatusCase):
    def test_loss_and_recovery_are_heard_while_muted(self) -> None:
        self.voice.mute()
        self.change("lost", "ok")
        self.change("ok", "lost")
        self.voice.speak("Routine message")
        self.assertTrue(self.voice.manager.wait_until_idle(2))
        self.assertEqual(self.backend.spoken, [LOST, RESTORED])

    def test_unchanged_status_is_silent(self) -> None:
        self.change("ok", "ok")
        self.change("lost", "lost")
        self.assertEqual(self.backend.spoken, [])

    def test_repeated_dropouts_are_not_hidden_by_cooldown(self) -> None:
        for _ in range(2):
            self.change("lost", "ok")
            self.change("ok", "lost")
        self.assertEqual(self.backend.spoken, [LOST, RESTORED] * 2)

    def test_persistence_starts_again_after_loss(self) -> None:
        persistence = PersistenceFilter(min_frames=3, window_frames=5)
        for _ in range(3):
            persistence.update([chair()])
        self.change("lost", "ok", persistence=persistence)
        self.assertEqual(persistence.update([chair()]), [])

    def test_route_progress_survives_loss_but_visible_cue_does_not(self) -> None:
        route = Route()
        route.observe([10])
        self.assertTrue(route.confirm(10))
        route.observe([20])
        self.change("lost", "ok", route=route)
        self.assertFalse(route.confirm(20))
        self.assertEqual(route.observe([20])["status"], "expected_visible")

    def test_lounge_branch_cannot_be_chosen_while_camera_is_lost(self) -> None:
        route = LoungeRoute()
        route.observe([10])
        route.confirm(10)
        route.observe([20, 30])
        self.change("lost", "ok", route=route)
        self.assertIsNone(route.choose("left"))
        self.assertEqual(route.state, "choice")


class SummaryKeyTests(StatusCase):
    def test_s_opens_the_summary_and_s_again_closes_it(self) -> None:
        main._handle_key(ord("s"), self.voice, None, None, "none")
        self.assertIsNotNone(self.voice.summary_popup())
        main._handle_key(ord("s"), self.voice, None, None, "none")
        self.assertIsNone(self.voice.summary_popup())
        self.assertTrue(self.voice.manager.wait_until_idle(2))
        self.assertIsNone(self.voice.summary_popup())  # it does not open again by itself
        self.assertEqual(self.backend.spoken, ["Nothing detected."])


class MainFailureTests(StatusCase):
    def test_detector_crash_is_announced_and_still_raised(self) -> None:
        frames = iter(range(100))
        cam = mock.Mock(status="ok", ended=False)
        cam.get_latest.side_effect = lambda: SimpleNamespace(
            frame_id=next(frames), timestamp=time.monotonic(), image=None)
        detector = mock.Mock()
        detector.detect.side_effect = [[], RuntimeError("GPU failure")]  # warm-up, then crash
        args = argparse.Namespace(source=None, fake=False, fast=False, device="cpu",
                                  no_voice=True, no_ui=True, route="none")
        with tempfile.TemporaryDirectory() as logs, \
                mock.patch.object(main, "parse_args", return_value=args), \
                mock.patch.object(main, "_build_voice", return_value=self.voice), \
                mock.patch.object(main, "Detector", return_value=detector), \
                mock.patch.object(main, "Camera", return_value=cam), \
                mock.patch.object(main, "camera_index_from_env", return_value=0), \
                mock.patch.object(main.cv2, "destroyAllWindows"), \
                mock.patch.object(main.config, "LOG_DIR", logs):
            with self.assertRaisesRegex(RuntimeError, "GPU failure"):
                main.main()
        self.assertEqual(self.backend.spoken[-1], STOPPED)
        self.assertLessEqual(set(self.backend.spoken), {READY, STOPPED})
        cam.stop.assert_called_once()

    def test_nothing_waiting_is_spoken_after_the_stopped_notice(self) -> None:
        # Holding the manager's lock keeps the speech thread from taking the first
        # message early, so all of them are still waiting when the failure happens.
        with self.voice.manager._cond:
            self.voice.speak({"type": "system", "event": "started"})
            self.voice.speak("Turn left at the junction.")
            self.voice.speak([chair()])
            self.assertEqual(self.voice.manager.pending_count, 3)
            main.announce_failure(self.voice)
        self.assertTrue(self.voice.manager.wait_until_idle(2))
        self.assertEqual(self.backend.spoken, [STOPPED])


if __name__ == "__main__":
    unittest.main()
