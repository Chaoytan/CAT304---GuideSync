"""Team debug overlay (OpenCV window; wearer hears speech only)."""
from __future__ import annotations

import cv2

from modules.obstacle_analyzer import get_priority
from src import config

PRIORITY_COLOURS = {  # BGR
    "high": (0, 0, 255),
    "medium": (0, 165, 255),
    "low": (0, 200, 0),
}


def _scale_box(box, scale: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return int(round(x1 * scale)), int(round(y1 * scale)), int(round(x2 * scale)), int(round(y2 * scale))


def draw(
    frame,
    detections,
    decision=None,
    fps=0.0,
    latency_ms=0.0,
    muted=False,
    checkpoint=None,
    camera_status="ok",
    detector_width=config.INPUT_WIDTH,
    last_message="",
):
    """Draw scaled Detection boxes, zone guides, status bar, and optional route banner."""
    out = frame.copy()
    h, w = out.shape[:2]
    scale = w / float(detector_width) if detector_width else 1.0

    for x in (int(w * config.ZONE_LEFT_END), int(w * config.ZONE_RIGHT_START)):
        cv2.line(out, (x, 0), (x, h), (255, 255, 0), 1)

    for d in detections:
        if isinstance(d, dict):
            label = d["label"]
            conf = d["confidence"]
            box = tuple(int(v) for v in d["bbox"])
            zone = d.get("zone", "")
        else:
            label = d.class_name
            conf = d.confidence
            box = _scale_box(d.box_xyxy, scale)
            zone = d.zone

        x1, y1, x2, y2 = box
        colour = PRIORITY_COLOURS.get(get_priority(label), (255, 255, 255))
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 2)
        caption = f"{label} {conf:.2f}" + (f" {zone}" if zone else "")
        cv2.putText(out, caption, (x1, max(y1 - 8, 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

    status = f"FPS {fps:.1f} | latency {latency_ms:.0f} ms | cam {camera_status} | voice {'OFF' if muted else 'ON'}"
    if checkpoint:
        status += f" | route {checkpoint.get('status', '')}"
    cv2.rectangle(out, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(out, status, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    banner = None
    banner_colour = (255, 255, 255)
    if checkpoint and checkpoint.get("text"):
        banner = checkpoint["text"]
        banner_colour = (0, 220, 255)
    elif decision:
        banner = decision["message"]
        banner_colour = PRIORITY_COLOURS.get(decision["priority"], (255, 255, 255))
    elif last_message:
        banner = last_message

    if banner:
        cv2.rectangle(out, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(out, banner, (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.85, banner_colour, 2)

    return out
