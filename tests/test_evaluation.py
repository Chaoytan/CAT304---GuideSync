"""Tests for the evaluation logic: IoU, one-to-one matching, labels, metrics.

Run from the project folder:
    python -m unittest discover tests -v
"""

import os
import sys
import tempfile
import unittest
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from detection_types import Detection  # noqa: E402
from evaluation import (  # noqa: E402
    ClassCounts, GroundTruth, add_counts, add_near_far_counts, format_ratio, iou, is_near,
    load_yolo_labels, match_image, overall,
)

TARGETS = ("person", "chair", "backpack", "bottle", "dining table")


def det(class_name: str, box: tuple, conf: float = 0.8) -> Detection:
    return Detection(0, 0.0, class_name, conf, box, "centre")


class IouTests(unittest.TestCase):
    def test_identical_disjoint_half(self) -> None:
        self.assertAlmostEqual(iou((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)
        # Overlap 5x10 = 50; union 100 + 100 - 50 = 150.
        self.assertAlmostEqual(iou((0, 0, 10, 10), (5, 0, 15, 10)), 50 / 150)

    def test_touching_edges_is_zero(self) -> None:
        self.assertEqual(iou((0, 0, 10, 10), (10, 0, 20, 10)), 0.0)


class MatchTests(unittest.TestCase):
    def test_true_positive(self) -> None:
        r = match_image([det("chair", (0, 0, 10, 10))], [GroundTruth("chair", (1, 0, 11, 10))])
        self.assertEqual((len(r.matches), len(r.false_positives), len(r.false_negatives)), (1, 0, 0))

    def test_iou_just_below_half_is_not_a_match(self) -> None:
        # IoU = 50 / 150 = 0.33
        r = match_image([det("chair", (0, 0, 10, 10))], [GroundTruth("chair", (5, 0, 15, 10))])
        self.assertEqual(len(r.matches), 0)
        self.assertEqual(r.false_positives[0][1], "poor box (IoU 0.33)")
        self.assertEqual(len(r.false_negatives), 1)

    def test_wrong_class(self) -> None:
        r = match_image([det("person", (0, 0, 10, 10))], [GroundTruth("chair", (0, 0, 10, 10))])
        self.assertEqual(r.false_positives[0][1], "wrong class (labelled chair)")
        self.assertEqual(len(r.false_negatives), 1)

    def test_one_to_one_duplicate(self) -> None:
        # Two detections on one chair: the higher confidence one matches.
        dets = [det("chair", (0, 0, 10, 10), 0.6), det("chair", (0, 0, 10, 10), 0.9)]
        r = match_image(dets, [GroundTruth("chair", (0, 0, 10, 10))])
        self.assertEqual(r.matches[0].detection.confidence, 0.9)
        self.assertEqual(r.false_positives[0][1], "duplicate (object already matched)")

    def test_each_detection_takes_best_free_box(self) -> None:
        truths = [GroundTruth("bottle", (0, 0, 10, 10)), GroundTruth("bottle", (100, 0, 110, 10))]
        dets = [det("bottle", (100, 0, 110, 10)), det("bottle", (1, 0, 11, 10))]
        r = match_image(dets, truths)
        self.assertEqual(len(r.matches), 2)
        self.assertEqual(r.false_negatives, [])

    def test_negative_frame(self) -> None:
        r = match_image([det("person", (0, 0, 10, 10))], [])
        self.assertEqual(r.false_positives[0][1], "nothing labelled there")


class CountTests(unittest.TestCase):
    def test_precision_recall_and_overall(self) -> None:
        counts = defaultdict(ClassCounts)
        add_counts(counts, match_image(
            [det("chair", (0, 0, 10, 10)), det("person", (50, 50, 60, 60))],
            [GroundTruth("chair", (0, 0, 10, 10)), GroundTruth("bottle", (80, 80, 90, 90))],
        ))
        self.assertEqual((counts["chair"].tp, counts["person"].fp, counts["bottle"].fn), (1, 1, 1))
        self.assertEqual(counts["chair"].precision, 1.0)
        self.assertIsNone(counts["person"].recall)  # nothing labelled -> no recall
        total = overall(counts)
        self.assertEqual((total.tp, total.fp, total.fn), (1, 1, 1))

    def test_format_ratio(self) -> None:
        self.assertEqual(format_ratio(17, 20), "0.85 (17/20)")
        self.assertEqual(format_ratio(0, 0), "n/a (0/0)")


class NearFarTests(unittest.TestCase):
    """Near = labelled box at least 50 px tall for chair (test value)."""

    def test_split_by_label_height(self) -> None:
        heights = {c: 50.0 for c in TARGETS}
        near_chair = GroundTruth("chair", (0, 0, 40, 60))  # 60 px tall -> near
        far_chair = GroundTruth("chair", (100, 0, 120, 30))  # 30 px tall -> far
        far_bottle = GroundTruth("bottle", (200, 0, 210, 20))  # missed, far
        dets = [det("chair", (0, 0, 40, 60)), det("chair", (100, 0, 120, 30)),
                det("person", (300, 0, 340, 80))]  # person: false positive
        r = match_image(dets, [near_chair, far_chair, far_bottle])
        near, far = defaultdict(ClassCounts), defaultdict(ClassCounts)
        add_near_far_counts(near, far, r, heights)
        self.assertEqual((near["chair"].tp, far["chair"].tp), (1, 1))
        self.assertEqual((near["bottle"].fn, far["bottle"].fn), (0, 1))
        self.assertEqual(near["person"].fp, 1)  # false positives always count as near
        self.assertEqual(far["person"].fp, 0)

    def test_boundary_counts_as_near(self) -> None:
        self.assertTrue(is_near(GroundTruth("bottle", (0, 10, 5, 60)), {"bottle": 50.0}))


class LabelTests(unittest.TestCase):
    def write(self, text: str) -> str:
        f = tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False)
        f.write(text)
        f.close()
        self.addCleanup(os.remove, f.name)
        return f.name

    def test_yolo_to_pixels_and_other_classes_skipped(self) -> None:
        names = ["chair", "cup"]  # the labelling tool's own order
        path = self.write("0 0.5 0.5 0.25 0.5\n1 0.1 0.1 0.1 0.1\n")
        truths = load_yolo_labels(path, names, 640, 360, TARGETS)
        self.assertEqual(len(truths), 1)  # cup ignored
        self.assertEqual(truths[0].class_name, "chair")
        self.assertEqual(truths[0].box_xyxy, (240.0, 90.0, 400.0, 270.0))

    def test_empty_file_is_negative_frame(self) -> None:
        self.assertEqual(load_yolo_labels(self.write(""), ["chair"], 640, 360, TARGETS), [])

    def test_bad_lines_rejected(self) -> None:
        with self.assertRaises(ValueError):
            load_yolo_labels(self.write("0 0.5 0.5\n"), ["chair"], 640, 360, TARGETS)
        with self.assertRaises(ValueError):
            load_yolo_labels(self.write("3 0.5 0.5 0.1 0.1\n"), ["chair"], 640, 360, TARGETS)


if __name__ == "__main__":
    unittest.main()
