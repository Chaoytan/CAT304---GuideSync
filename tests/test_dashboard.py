import unittest

import numpy as np

from src.detection_types import Detection
from ui.dashboard import draw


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


if __name__ == "__main__":
    unittest.main()
