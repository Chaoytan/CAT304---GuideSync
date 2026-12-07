"""Tests for the operator overlay (no camera needed).

These check that drawing works and puts pixels in the expected places,
not how the overlay looks. Look at the live window for that.

Run from the project folder:
    python -m unittest discover tests -v
"""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from detection_types import Detection  # noqa: E402
from overlay import GREEN, GREY, draw_boxes, draw_overlay, draw_status_bar  # noqa: E402


def blank() -> np.ndarray:
    """A black 640x360 frame, the size the detector uses."""
    return np.zeros((360, 640, 3), dtype=np.uint8)


def box(class_name: str, x1: float) -> Detection:
    return Detection(0, 0.0, class_name, 0.8, (x1, 100.0, x1 + 100, 250.0), "left")


class OverlayTests(unittest.TestCase):
    def test_accepted_box_is_green_and_others_grey(self) -> None:
        image = blank()
        chair, bottle = box("chair", 50), box("bottle", 450)
        draw_boxes(image, [chair, bottle], accepted=[chair])
        self.assertEqual(tuple(image[175, 50]), GREEN)  # left edge of chair box
        self.assertEqual(tuple(image[175, 450]), GREY)  # left edge of bottle box

    def test_zone_lines_drawn(self) -> None:
        image = blank()
        draw_boxes(image, [])
        self.assertTrue(image[300, 213].any())  # line at 1/3 of 640
        self.assertTrue(image[300, 426].any())  # line at 2/3 of 640
        self.assertFalse(image[300, 320].any())  # nothing in between

    def test_status_bar_only_at_top(self) -> None:
        image = blank()
        draw_status_bar(image, 29.8, "lost", "Chair, centre of view")
        self.assertTrue(image[:22].any())
        self.assertFalse(image[30:].any())

    def test_full_overlay_does_not_crash_on_empty(self) -> None:
        image = blank()
        draw_overlay(image, [], [], 0.0, "ok")
        self.assertTrue(image.any())


if __name__ == "__main__":
    unittest.main()
