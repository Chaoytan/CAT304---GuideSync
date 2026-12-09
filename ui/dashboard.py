"""Team debug overlay (OpenCV window; wearer hears speech only)."""
from __future__ import annotations

import textwrap

import cv2

from modules.obstacle_analyzer import get_priority
from src import config

PRIORITY_COLOURS = {  # BGR
    "high": (0, 0, 255),
    "medium": (0, 165, 255),
    "low": (0, 200, 0),
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX


def _scale_box(box, scale: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    return int(round(x1 * scale)), int(round(y1 * scale)), int(round(x2 * scale)), int(round(y2 * scale))


def _wrap_banner(text: str, max_width: int, font_scale: float, thickness: int) -> list[str]:
    """Wrap banner text to fit within ``max_width`` pixels."""
    if not text:
        return []
    if cv2.getTextSize(text, _FONT, font_scale, thickness)[0][0] <= max_width:
        return [text]

    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if cv2.getTextSize(candidate, _FONT, font_scale, thickness)[0][0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    # Fallback for an unbroken long token
    if len(lines) == 1 and cv2.getTextSize(lines[0], _FONT, font_scale, thickness)[0][0] > max_width:
        return textwrap.wrap(lines[0], width=max(20, len(lines[0]) // 2))
    return lines


def _format_checkpoint_status(checkpoint: dict) -> str:
    """Format checkpoint status with expected and seen marker IDs."""
    status = checkpoint.get("status", "")
    expected = checkpoint.get("expected")
    seen = checkpoint.get("seen")
    parts = [f"route {status}"]
    if expected is not None:
        parts.append(f"exp:{expected}")
    if seen is not None:
        parts.append(f"seen:{seen}")
    return " ".join(parts)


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
    """Draw scaled Detection boxes, zone guides, status bar, and wrapped route/message banner."""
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
        cv2.putText(out, caption, (x1, max(y1 - 8, 18)), _FONT, 0.6, colour, 2)

    status = f"FPS {fps:.1f} | latency {latency_ms:.0f} ms | cam {camera_status} | voice {'OFF' if muted else 'ON'}"
    if checkpoint:
        status += f" | {_format_checkpoint_status(checkpoint)}"
    status_scale = 0.65 if w >= 1000 else 0.5
    cv2.rectangle(out, (0, 0), (w, 34), (0, 0, 0), -1)
    cv2.putText(out, status, (10, 24), _FONT, status_scale, (255, 255, 255), 2)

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
        banner_scale = 0.75 if w >= 1000 else 0.55
        thickness = 2 if w >= 1000 else 1
        lines = _wrap_banner(banner, max(w - 20, 100), banner_scale, thickness)
        line_h = int(28 * banner_scale / 0.75) + 8
        bar_h = max(40, len(lines) * line_h + 12)
        cv2.rectangle(out, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        for idx, line in enumerate(lines):
            y = h - bar_h + 24 + idx * line_h
            cv2.putText(out, line, (10, min(y, h - 8)), _FONT, banner_scale, banner_colour, thickness)

    return out
