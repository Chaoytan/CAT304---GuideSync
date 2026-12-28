import unittest
from unittest.mock import MagicMock

import cv2
import numpy as np

from src.detection_types import Detection
from src.dashboard import _fit_scale, _format_checkpoint_status, _wrap_banner, add_key_guide, draw, keys_for_route


class TestDashboard(unittest.TestCase):
    def test_draw_scales_detection_boxes_and_returns_copy(self):
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        # 640x360 box (100, 50, 200, 150) scales 3x to (300, 150, 600, 450) on 1920x1080
        detections = [Detection(1, 1.0, "person", 0.91, (100.0, 50.0, 200.0, 150.0), "left")]

        out = draw(
            frame,
            detections,
            fps=30.0,
            latency_ms=12.0,
            muted=False,
            camera_status="ok",
            last_message="Person, left of view.",
        )
        self.assertEqual(out.shape, frame.shape)
        self.assertIsNot(out, frame)
        self.assertEqual(int(frame.sum()), 0)
        # Verify scaled box top-left edge is drawn in red (high priority for person)
        self.assertEqual(tuple(out[300, 300]), (0, 0, 255))

    def test_checkpoint_status_and_wrapped_banner(self):
        checkpoint = {
            "status": "expected_visible",
            "expected": 10,
            "seen": [10],
            "text": "Entrance marker identified. This is the start of the demonstration route.",
        }
        status_text = _format_checkpoint_status(checkpoint)
        self.assertEqual(status_text, "route expected_visible | expected 10 | seen [10]")

        lines = _wrap_banner(checkpoint["text"], max_width=300, font_scale=0.55, thickness=1)
        self.assertGreaterEqual(len(lines), 2)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw(frame, [], checkpoint=checkpoint, fps=25.0, latency_ms=10.0)
        self.assertGreater(int(out[:34].sum()), 0)
        self.assertGreater(int(out[-60:].sum()), 0)

    def test_key_guide_is_left_of_the_picture_and_leaves_it_unchanged(self):
        for shape in ((1080, 1920, 3), (1920, 1080, 3), (480, 640, 3)):
            with self.subTest(shape=shape):
                view = np.full(shape, 90, dtype=np.uint8)
                out = add_key_guide(view, keys_for_route("lounge"))
                panel_width = out.shape[1] - shape[1]
                self.assertEqual(out.shape[0], shape[0])
                self.assertTrue(np.array_equal(out[:, panel_width:], view))
                panel = out[:, :panel_width]
                self.assertGreater(int(panel.sum()), 0)
                self.assertEqual(int(panel[:, -5:].sum()), 0)  # no text cut off at the right edge
                self.assertEqual(int(panel[-20:].sum()), 0)  # all keys fit in the height

    def test_fit_scale_makes_long_text_fit(self):
        text = "FPS 18.2 | latency 120 ms | cam ok | voice OFF | route expected_visible exp:[20, 30] seen:[20, 30, 40]"
        self.assertEqual(_fit_scale("short", 1.15, 2, 1900), 1.15)
        for max_width in range(600, 1901, 50):
            scale = _fit_scale(text, 1.15, 2, max_width)
            width = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)[0][0]
            self.assertLessEqual(width, max_width)

    def test_long_status_and_edge_label_stay_inside_the_picture(self):
        checkpoint = {"status": "expected_visible", "expected": [20, 30], "seen": [20, 30, 40, 50]}
        for shape in ((1080, 1920, 3), (1920, 1080, 3)):
            with self.subTest(shape=shape):
                box = (600.0, 100.0, 639.0, 300.0)  # touches the right edge
                detections = [Detection(1, 1.0, "dining table", 0.91, box, "right")]
                out = draw(np.zeros(shape, dtype=np.uint8), detections, fps=30.0, latency_ms=120.0, checkpoint=checkpoint)
                self.assertEqual(int(out[:56, -5:].sum()), 0)  # status text ends before the edge
                top = round(100 * shape[1] / 640)
                self.assertEqual(int(out[top - 45:top - 5, -4:].sum()), 0)  # so does the label

    def test_key_guide_lists_only_keys_that_work_for_the_route(self):
        import main

        def letters(route_mode):
            return {k for text in keys_for_route(route_mode) for k in text.split(" = ")[0].split(" / ")}

        self.assertEqual(letters("none"), set("mvsq"))
        self.assertEqual(letters("basic"), set("mvsqcx"))
        self.assertEqual(letters("lounge"), set("mvsqcxlr"))
        for route_mode in ("none", "basic", "lounge"):
            for letter in "abcdefghijklmnopqrstuvwxyz":
                voice, route = MagicMock(muted=False), MagicMock()
                keep_running, _ = main._handle_key(
                    ord(letter), voice, None if route_mode == "none" else route, {"expected": 10}, route_mode
                )
                works = not keep_running or bool(voice.method_calls) or bool(route.method_calls)
                self.assertEqual(works, letter in letters(route_mode), (route_mode, letter))


if __name__ == "__main__":
    unittest.main()
