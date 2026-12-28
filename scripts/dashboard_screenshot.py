"""Run the real GuideSync app and save the dashboard as a picture with `p`.

A normal screenshot only has the size of the window. This script starts main.py
unchanged and saves the same dashboard at full camera size.

Run from the project folder, with the same options as main.py:
    python -m scripts.dashboard_screenshot --route lounge

If the camera is mounted sideways, add `--rotate left` or `--rotate right` to
turn the picture 90 degrees before detection and marker reading. The picture is
then tall (1080x1920). Turning the camera itself keeps the wide view.

Keys: `p` saves a picture into reports/. All main.py keys still work.
"""

import argparse
import sys
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import main as app  # the real app, not changed
import cv2

OUTPUT_DIR = Path(__file__).resolve().parents[1] / "reports"
TALL_WINDOW_SIZE = (700, 800)
ROTATIONS = {"left": cv2.ROTATE_90_COUNTERCLOCKWISE, "right": cv2.ROTATE_90_CLOCKWISE}

_show = cv2.imshow
_wait = cv2.waitKey
_latest = {"view": None}


def show_and_remember(name: str, view) -> None:
    """Show the dashboard and remember the full-size picture."""
    if _latest["view"] is None:
        print("Press p in the window to save a picture.")
        if view.shape[0] > view.shape[1]:
            cv2.resizeWindow(name, *TALL_WINDOW_SIZE)
    _latest["view"] = view
    _show(name, view)


def wait_and_save(delay: int = 1) -> int:
    """Read one key. Save the picture on `p`, pass every key on to main.py."""
    key = _wait(delay)
    if key & 0xFF == ord("p") and _latest["view"] is not None:
        path = OUTPUT_DIR / f"dashboard_{datetime.now():%Y%m%d_%H%M%S}.png"
        OUTPUT_DIR.mkdir(exist_ok=True)
        saved = cv2.imwrite(str(path), _latest["view"])
        print(f"Saved {path}" if saved else f"Could not save {path}")
    return key


def rotated_camera(direction: str):
    """Return a Camera class whose frames are turned 90 degrees to one side."""

    class RotatedCamera(app.Camera):
        _turned = None  # last turned frame, so each frame is turned only once

        def get_latest(self):
            """Return the newest frame, turned."""
            frame = super().get_latest()
            if frame is None:
                return None
            if self._turned is None or self._turned.frame_id != frame.frame_id:
                self._turned = replace(frame, image=cv2.rotate(frame.image, ROTATIONS[direction]))
            return self._turned

    return RotatedCamera


def take_rotate_option() -> str | None:
    """Read --rotate and leave all other options for main.py."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--rotate", choices=sorted(ROTATIONS))
    options, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    return options.rotate


if __name__ == "__main__":
    rotate = take_rotate_option()
    if rotate:
        app.Camera = rotated_camera(rotate)
    cv2.imshow = show_and_remember
    cv2.waitKey = wait_and_save
    app.main()
