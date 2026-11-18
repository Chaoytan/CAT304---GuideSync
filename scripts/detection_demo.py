"""Live demo of src/detection.py.

Captures from the USB camera, runs YOLO11n on the newest frame, draws the
boxes, and every 5 seconds prints the detector FPS and what it found.
Press q to quit.

Run from the project folder:
    $env:CAM_INDEX = "1"
    python scripts/detection_demo.py
"""

import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from capture import Camera, camera_index_from_env  # noqa: E402
from detection import Detector, resize_to_width  # noqa: E402

import cv2  # noqa: E402

REPORT_EVERY_S = 5.0


def draw(image, detections) -> None:
    """Draw boxes, labels and the two zone lines on the small frame."""
    h, w = image.shape[:2]
    for x in (w // 3, 2 * w // 3):
        cv2.line(image, (x, 0), (x, h), (255, 255, 0), 1)
    for d in detections:
        x1, y1, x2, y2 = (int(v) for v in d.box_xyxy)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{d.class_name} {d.confidence:.2f} {d.zone}"
        cv2.putText(image, label, (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)


def main() -> None:
    """Run the camera and detector together and report FPS and detections."""
    detector = Detector()
    camera = Camera(camera_index_from_env())
    camera.start()
    print("Camera accepted:", camera.accepted_settings())

    last_id = -1
    processed = 0
    seen = Counter()
    window_start = time.monotonic()
    try:
        while True:
            frame = camera.get_latest()
            if frame is not None and frame.frame_id != last_id:
                last_id = frame.frame_id
                detections = detector.detect(frame)
                processed += 1
                seen.update(d.class_name for d in detections)
                small = resize_to_width(frame.image, detector.input_width)
                draw(small, detections)
                cv2.imshow("detection_demo", small)

            elapsed = time.monotonic() - window_start
            if elapsed >= REPORT_EVERY_S:
                print(f"Detector FPS: {processed / elapsed:.1f} ({processed} frames in {elapsed:.1f} s), "
                      f"camera {camera.status}, detections: {dict(seen)}")
                processed, seen, window_start = 0, Counter(), time.monotonic()

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        camera.stop()
        cv2.destroyAllWindows()
        print("Stopped cleanly.")


if __name__ == "__main__":
    main()
