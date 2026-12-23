"""Play a fake-detector scenario and print what changes, frame by frame.

Shows teammates what the message manager will receive. Only changes are
printed (an object appears, moves zone, disappears, or the camera is lost),
so the output stays short. Flickering objects will appear and disappear.

Run from the project folder (no camera or YOLO needed):
    python scripts/detection/fake_demo.py                    # built-in demo, real time (18 s)
    python scripts/detection/fake_demo.py --fast             # same, instantly
    python scripts/detection/fake_demo.py --scenario my.json # your own scenario
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.fake_detector import DEMO_LENGTH_S, DEMO_SCENARIO, FakeDetector, load_scenario  # noqa: E402


def main() -> None:
    """Run the scenario and print each change."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", help="JSON scenario file (default: built-in demo)")
    parser.add_argument("--length", type=float, default=DEMO_LENGTH_S, help="seconds to play")
    parser.add_argument("--fast", action="store_true", help="do not wait between frames")
    args = parser.parse_args()

    scenario = load_scenario(args.scenario) if args.scenario else DEMO_SCENARIO
    fake = FakeDetector(scenario, args.length)

    start = None
    previous = None
    frames = 0
    for tick in fake.run(realtime=not args.fast):
        start = tick.timestamp if start is None else start
        frames += 1
        now = (tick.camera_status, sorted((d.class_name, d.zone) for d in tick.detections))
        if now != previous:
            seen = ", ".join(f"{c} ({z})" for c, z in now[1]) or "nothing"
            print(f"t={tick.timestamp - start:5.2f} s  frame {tick.frame_id:4d}  camera {now[0]:4}  {seen}")
            previous = now
    print(f"Done: {frames} frames.")


if __name__ == "__main__":
    main()
