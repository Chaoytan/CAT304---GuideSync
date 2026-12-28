"""Live demo of src/capture.py.

Shows the latest camera frame, prints the real camera FPS every 5 seconds,
and prints whenever the camera status changes (ok / lost). Press q to quit.

Run from the project folder:
    $env:CAM_INDEX = "0"   # only if the camera is not index 1
    python scripts/detection/capture_demo.py
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.capture import Camera, camera_index_from_env  # noqa: E402  (after path setup)

import cv2  # noqa: E402

DISPLAY_WIDTH = 960  # window size only; the camera still captures 1920x1080
REPORT_EVERY_S = 5.0


def main() -> None:
    """Open the camera, show frames, and report FPS and status."""
    camera = Camera(camera_index_from_env())
    camera.start()
    print("Camera accepted:", camera.accepted_settings())

    last_id = -1
    new_frames = 0
    window_start = time.monotonic()
    last_status = ""
    try:
        while True:
            status = camera.status
            if status != last_status:
                print(f"Camera status: {status}")
                last_status = status

            frame = camera.get_latest()
            if frame is not None and frame.frame_id != last_id:
                new_frames += frame.frame_id - last_id if last_id >= 0 else 1
                last_id = frame.frame_id
                h, w = frame.image.shape[:2]
                small = cv2.resize(frame.image, (DISPLAY_WIDTH, int(h * DISPLAY_WIDTH / w)))
                cv2.imshow("capture_demo", small)

            elapsed = time.monotonic() - window_start
            if elapsed >= REPORT_EVERY_S:
                print(f"Real FPS: {new_frames / elapsed:.1f} ({new_frames} frames in {elapsed:.1f} s)")
                new_frames = 0
                window_start = time.monotonic()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()
