import unittest

import numpy as np

from src.detection_types import Detection
from src.dashboard import _format_checkpoint_status, _wrap_banner, draw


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
        self.assertIn("route expected_visible", status_text)
        self.assertIn("exp:10", status_text)
        self.assertIn("seen:[10]", status_text)

        lines = _wrap_banner(checkpoint["text"], max_width=300, font_scale=0.55, thickness=1)
        self.assertGreaterEqual(len(lines), 2)

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        out = draw(frame, [], checkpoint=checkpoint, fps=25.0, latency_ms=10.0)
        self.assertGreater(int(out[:34].sum()), 0)
        self.assertGreater(int(out[-60:].sum()), 0)


if __name__ == "__main__":
    unittest.main()
