"""Tests for zone assignment and the persistence filter (no camera needed).

Run from the project folder:
    python -m unittest discover tests -v
"""

import unittest
from unittest import mock

from src import config
from src.detection import Detection, PersistenceFilter
from src.zones import path_borders, zone_for_box, zone_for_object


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


class WalkingPathTests(unittest.TestCase):
    """Objects of a known size, placed in a corridor in front of a 640-pixel-wide picture."""

    def zone(self, name: str, side_m: float, distance_m: float, width: int = 640) -> str:
        pixels = config.MARKER_FOCAL_RATIO * 640 / distance_m  # pixels per metre
        x = 320 + side_m * pixels
        half = config.OBJECT_WIDTH_AT_3_M[name] * 3 / distance_m / 2
        high = config.OBJECT_HEIGHT_AT_3_M[name] * 3 / distance_m
        box = (x - half, 10, x + half, 10 + high)
        return zone_for_object(name, tuple(v * width / 640 for v in box), width)

    def test_same_place_in_the_corridor_gives_the_same_zone_at_every_distance(self) -> None:
        for metres in (1.5, 2, 3):
            for side, zone in ((-0.7, "left"), (-0.2, "centre"), (0, "centre"), (0.2, "centre"), (0.7, "right")):
                self.assertEqual(self.zone("bottle", side, metres), zone, (metres, side))
                self.assertEqual(self.zone("bottle", side, metres, width=1920), zone, (metres, side))

    def test_near_object_a_little_to_the_side_is_still_in_the_way(self) -> None:
        self.assertEqual(self.zone("bottle", 0.3, 1), "centre")  # the fixed zones said "right"

    def test_path_does_not_get_narrower_beyond_the_measured_range(self) -> None:
        self.assertEqual(path_borders(8), path_borders(3))
        self.assertLess(path_borders(1)[0], path_borders(2)[0])
        self.assertGreater(path_borders(0.1)[0], 0)

    def test_fixed_zones_without_a_distance_or_a_path(self) -> None:
        box = (380, 0, 390, 50)  # centre at 60.2%
        self.assertEqual(zone_for_object("lamp", box, 640), "right")
        self.assertEqual(zone_for_object("person", (270, 0, 280, 156), 640), "left")
        with mock.patch.object(config, "PATH_HALF_WIDTH_M", None):
            self.assertEqual(zone_for_object("person", (270, 0, 280, 156), 640), "centre")


if __name__ == "__main__":
    unittest.main()
