import unittest

import cv2
import numpy as np

from src.navigation.direction_checkpoint import MarkerReader, Route, locate_objects, nearest_markers
from src.navigation.lounge import LoungeRoute


class TestDirectionCheckpoint(unittest.TestCase):
    def test_positions_and_boundaries(self):
        for x, side in [(30, "left"), (132, "left"), (134, "centre"), (166, "centre"), (168, "right")]:
            result = locate_objects(300, 100, [{"label": "chair", "bbox": [x - 5, 0, x + 5, 50]}])
            self.assertEqual(result[0]["position"], side)

    def test_invalid_and_empty_boxes(self):
        self.assertEqual(locate_objects(640, 480, []), [])
        self.assertEqual(locate_objects(640, 480, [{"label": "chair", "bbox": [800, 0, 820, 40]}]), [])

    def test_no_accidental_progress(self):
        route = Route()
        for ids, status in [
            ([20], "out_of_order"),
            ([49], "unknown"),
            ([10, 20], "ambiguous"),
            ([], "not_visible"),
        ]:
            self.assertEqual(route.observe(ids)["status"], status)
            self.assertFalse(route.confirm(10))

        route.observe([10])
        route.observe([])
        self.assertFalse(route.confirm(10))

    def test_route(self):
        route = Route()
        for marker_id in (10, 20, 30):
            event = route.observe([marker_id])
            self.assertTrue(event["text"])
            self.assertEqual(event, route.observe([marker_id]))
            self.assertTrue(route.confirm(marker_id))
            self.assertFalse(route.confirm(marker_id))

        self.assertEqual(route.observe([30])["status"], "complete")
        route.reset()
        self.assertEqual(route.observe([10])["status"], "expected_visible")


def corridor(*markers, dictionary: int = cv2.aruco.DICT_4X4_100) -> np.ndarray:
    """Draw (id, distance in metres, x) markers on a 1080p picture; one is 240 px wide at 1 m."""
    picture = np.full((1080, 1920, 3), 200, dtype=np.uint8)
    for marker_id, distance, x in markers:
        size = round(240 / distance)
        image = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(dictionary), marker_id, size)
        picture[500:500 + size, x:x + size] = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return picture


class TestNearestMarkers(unittest.TestCase):
    def setUp(self):
        self.reader = MarkerReader("DICT_4X4_100")

    def test_marker_further_down_the_corridor_is_ignored(self):
        for gap in (3, 4, 5):
            for near in (1, 2, 3):
                with self.subTest(near=near, gap=gap):
                    far_only = corridor((20, near + gap, 1100))
                    self.assertEqual(self.reader.read(far_only), [20])  # it is readable on its own
                    self.assertEqual(self.reader.read(corridor((10, near, 500), (20, near + gap, 1100))), [10])

    def test_route_accepts_the_near_marker_with_the_next_one_in_view(self):
        reader, route = MarkerReader(), Route()
        picture = corridor((10, 1.5, 500), (20, 4.5, 1100), dictionary=cv2.aruco.DICT_4X4_50)
        self.assertEqual(route.observe(reader.read(picture))["status"], "expected_visible")

    def test_junction_pair_is_kept_and_a_far_marker_is_not(self):
        route = LoungeRoute()
        route.state = "choice"
        seen = self.reader.read(corridor((20, 2, 300), (30, 2.5, 900), (50, 6, 1500)))
        self.assertEqual(sorted(seen), [20, 30])
        self.assertEqual(route.observe(seen)["status"], "choice_visible")

    def test_markers_at_a_similar_distance_stay_ambiguous(self):
        seen = self.reader.read(corridor((10, 2, 300), (40, 2.2, 900)))
        self.assertEqual(LoungeRoute().observe(seen)["status"], "ambiguous")

    def test_marker_seen_at_an_angle_is_not_mistaken_for_a_far_one(self):
        front = [(0, 0), (100, 0), (100, 100), (0, 100)]
        turned = [(300, 0), (350, 5), (350, 95), (300, 100)]  # half as wide, same height
        self.assertEqual(nearest_markers([front, turned], [20, 30]), [20, 30])

    def test_no_markers(self):
        self.assertEqual(self.reader.read(corridor()), [])


if __name__ == "__main__":
    unittest.main()
