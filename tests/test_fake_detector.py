"""Tests for the fake detector (no camera, no YOLO).

Run from the project folder:
    python -m unittest discover tests -v
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from fake_detector import (  # noqa: E402
    CAMERA_LOST, DEMO_LENGTH_S, DEMO_SCENARIO, FakeDetector, ScriptEvent, load_scenario,
)


def ticks(scenario, length_s, **kwargs):
    """Run a scenario in fast mode and return all ticks."""
    return list(FakeDetector(scenario, length_s, **kwargs).run(realtime=False))


class FakeDetectorTests(unittest.TestCase):
    def test_frame_count_and_timestamps(self) -> None:
        out = ticks([ScriptEvent("chair", 0, 1)], 2.0, fps=30)
        self.assertEqual(len(out), 60)
        self.assertEqual(out[30].frame_id, 30)
        self.assertAlmostEqual(out[30].timestamp, 1.0)

    def test_event_window(self) -> None:
        out = ticks([ScriptEvent("chair", 1.0, 2.0, zone="left")], 3.0, fps=10)
        seen = [i for i, t in enumerate(out) if t.detections]
        self.assertEqual(seen, list(range(10, 20)))  # frames 10..19 = 1.0 s to 1.9 s
        d = out[10].detections[0]
        self.assertEqual((d.class_name, d.zone, d.frame_id), ("chair", "left", 10))

    def test_box_centre_is_in_its_zone(self) -> None:
        for zone, (low, high) in {"left": (0, 213), "centre": (214, 426), "right": (427, 640)}.items():
            d = ticks([ScriptEvent("bottle", 0, 1, zone=zone)], 0.1)[0].detections[0]
            centre = (d.box_xyxy[0] + d.box_xyxy[2]) / 2
            self.assertTrue(low <= centre <= high, f"{zone}: centre {centre}")

    def test_camera_lost_hides_detections(self) -> None:
        scenario = [ScriptEvent("chair", 0, 3), ScriptEvent(CAMERA_LOST, 1, 2)]
        out = ticks(scenario, 3.0, fps=10)
        self.assertEqual([t.camera_status for t in out[9:12]], ["ok", "lost", "lost"])
        self.assertEqual(out[15].detections, [])
        self.assertEqual(out[20].camera_status, "ok")
        self.assertEqual(len(out[20].detections), 1)

    def test_miss_rate_is_roughly_right_and_repeatable(self) -> None:
        scenario = [ScriptEvent("bottle", 0, 100, miss_rate=0.3)]
        first = [bool(t.detections) for t in ticks(scenario, 100.0, fps=10)]
        again = [bool(t.detections) for t in ticks(scenario, 100.0, fps=10)]
        self.assertEqual(first, again)  # same seed -> same flicker
        self.assertTrue(600 <= sum(first) <= 800, f"seen in {sum(first)}/1000 frames")

    def test_bad_events_rejected(self) -> None:
        with self.assertRaises(ValueError):
            ScriptEvent("cup", 0, 1)  # not one of the five classes
        with self.assertRaises(ValueError):
            ScriptEvent("chair", 0, 1, zone="middle")
        with self.assertRaises(ValueError):
            ScriptEvent("chair", 2, 1)

    def test_load_scenario_from_json(self) -> None:
        events = [{"class_name": "chair", "zone": "right", "start_s": 0, "end_s": 1}]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(events, f)
        try:
            loaded = load_scenario(f.name)
        finally:
            os.remove(f.name)
        self.assertEqual(loaded, [ScriptEvent("chair", 0, 1, zone="right")])

    def test_demo_scenario_runs(self) -> None:
        out = ticks(DEMO_SCENARIO, DEMO_LENGTH_S)
        self.assertEqual(len(out), int(DEMO_LENGTH_S * 30))
        self.assertIn("lost", {t.camera_status for t in out})
        self.assertEqual(out[-1].detections, [])  # ends with an empty view


if __name__ == "__main__":
    unittest.main()
