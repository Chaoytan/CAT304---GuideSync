"""Tests for zone assignment and the persistence filter (no camera needed).

Run from the project folder:
    python -m unittest discover tests -v
"""

import unittest

from src.detection import Detection, PersistenceFilter, zone_for_box


def make(class_name: str, frame_id: int = 0) -> Detection:
    """Build a Detection with dummy values except the class name."""
    return Detection(frame_id, 0.0, class_name, 0.9, (0, 0, 10, 10), "left")


class ZoneTests(unittest.TestCase):
    """Box centre decides the zone; frame is 640 px wide, lines at 256 and 384."""

    def test_left_centre_right(self) -> None:
        self.assertEqual(zone_for_box((0, 0, 100, 50), 640), "left")  # centre 50
        self.assertEqual(zone_for_box((270, 0, 370, 50), 640), "centre")  # centre 320
        self.assertEqual(zone_for_box((540, 0, 640, 50), 640), "right")  # centre 590

    def test_wide_box_uses_centre(self) -> None:
        # Spans all three zones, centre 320 -> centre.
        self.assertEqual(zone_for_box((0, 0, 640, 50), 640), "centre")

    def test_boundaries(self) -> None:
        # Exactly on a line goes to the zone on its right.
        self.assertEqual(zone_for_box((255, 0, 255, 0), 640), "left")
        self.assertEqual(zone_for_box((256, 0, 256, 0), 640), "centre")
        self.assertEqual(zone_for_box((384, 0, 384, 0), 640), "right")

    def test_box_across_the_whole_centre_is_in_the_way(self) -> None:
        # Its centre is at 230 px, which alone would be "left".
        self.assertEqual(zone_for_box((60, 0, 400, 300), 640), "centre")
        self.assertEqual(zone_for_box((60, 0, 380, 300), 640), "left")

    def test_custom_boundaries(self) -> None:
        # Equal thirds, the old setting.
        self.assertEqual(zone_for_box((190, 0, 220, 50), 640, 1 / 3, 2 / 3), "left")  # 205 = 32%
        self.assertEqual(zone_for_box((230, 0, 270, 50), 640, 1 / 3, 2 / 3), "centre")  # 250 = 39%


class PersistenceTests(unittest.TestCase):
    """Class must appear in at least 3 of the last 5 frames."""

    def setUp(self) -> None:
        self.filter = PersistenceFilter(min_frames=3, window_frames=5)

    def test_needs_three_frames(self) -> None:
        self.assertEqual(self.filter.update([make("chair")]), [])
        self.assertEqual(self.filter.update([make("chair")]), [])
        self.assertEqual(len(self.filter.update([make("chair")])), 1)

    def test_single_frame_flicker_is_dropped(self) -> None:
        self.filter.update([make("bottle")])
        for _ in range(4):
            self.assertEqual(self.filter.update([]), [])
        self.assertEqual(self.filter.update([make("bottle")]), [])

    def test_tolerates_missed_frames(self) -> None:
        # chair, miss, chair, miss, chair -> 3 of 5 -> accepted.
        for detections in ([make("chair")], [], [make("chair")], []):
            self.filter.update(detections)
        self.assertEqual(len(self.filter.update([make("chair")])), 1)

    def test_old_frames_leave_the_window(self) -> None:
        for _ in range(3):
            self.filter.update([make("person")])
        for _ in range(3):
            self.filter.update([])
        # Window is now: person, person, -, -, - ... next frame pushes one more out.
        self.assertEqual(self.filter.update([make("person")]), [])

    def test_classes_counted_separately(self) -> None:
        for _ in range(2):
            self.filter.update([make("chair"), make("bottle")])
        accepted = self.filter.update([make("chair")])
        self.assertEqual([d.class_name for d in accepted], ["chair"])

    def test_two_objects_one_frame_count_once(self) -> None:
        self.filter.update([make("chair"), make("chair")])
        self.assertEqual(self.filter.count("chair"), 1)

    def test_bad_settings_rejected(self) -> None:
        with self.assertRaises(ValueError):
            PersistenceFilter(min_frames=6, window_frames=5)


if __name__ == "__main__":
    unittest.main()
