import unittest

from modules import obstacle_analyzer
from modules.obstacle_analyzer import get_priority, is_target_class, prioritize
from src import config
from src.detection_types import Detection


def _det(label: str, zone: str = "centre", conf: float = 0.9) -> Detection:
    return Detection(frame_id=1, timestamp=1.0, class_name=label, confidence=conf, box_xyxy=(100, 50, 200, 250), zone=zone)


class TestObstacleAnalyzerScope(unittest.TestCase):
    def test_no_proximity_or_distance_logic(self):
        self.assertFalse(hasattr(obstacle_analyzer, "get_proximity"))
        self.assertFalse(hasattr(config, "VERY_CLOSE_HEIGHT_FRAC"))
        self.assertFalse(hasattr(config, "NEAR_HEIGHT_FRAC"))

    def test_target_classes_and_priorities(self):
        self.assertEqual(get_priority("person"), "high")
        self.assertEqual(get_priority("chair"), "medium")
        self.assertEqual(get_priority("dining table"), "medium")
        self.assertEqual(get_priority("backpack"), "low")
        self.assertEqual(get_priority("bottle"), "low")

        for cls in config.TARGET_CLASSES:
            self.assertTrue(is_target_class(cls))
        for non_target in ("car", "truck", "couch", "cup"):
            self.assertFalse(is_target_class(non_target))

    def test_prioritize_filters_and_orders(self):
        items = [
            _det("car", "centre"),
            _det("bottle", "left"),
            _det("chair", "right"),
            _det("person", "left"),
        ]
        ordered = prioritize(items)
        self.assertEqual([d.class_name for d in ordered], ["person", "chair", "bottle"])


if __name__ == "__main__":
    unittest.main()
