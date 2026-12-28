"""Team debug overlay (OpenCV window; wearer hears speech only)."""
from __future__ import annotations

import textwrap
from functools import lru_cache

import cv2
import numpy as np

from src.obstacle_analyzer import get_priority
from src import config

PRIORITY_COLOURS = {  # BGR
    "high": (0, 0, 255),
    "medium": (0, 165, 255),
    "low": (0, 200, 0),
}
_FONT = cv2.FONT_HERSHEY_SIMPLEX
WINDOW_SIZE = (1440, 640)  # starting size; the operator can resize the window

GENERAL_KEYS = ("m = mute / unmute", "v = repeat message", "s = summary", "q = quit")
ROUTE_KEYS = ("c = confirm checkpoint", "x = reset route")
LOUNGE_KEYS = ("l / r = left / right",)


def open_window(name: str) -> None:
    """Open a resizable window, so the 1080p dashboard is not cut off on a laptop screen."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, *WINDOW_SIZE)


def keys_for_route(route_mode: str) -> tuple[str, ...]:
    """Return the key descriptions that apply to the chosen --route option."""
    if route_mode == "lounge":
        return ROUTE_KEYS + LOUNGE_KEYS + GENERAL_KEYS
    if route_mode == "basic":
        return ROUTE_KEYS + GENERAL_KEYS
    return GENERAL_KEYS


@lru_cache(maxsize=4)
def _key_panel(height: int, keys: tuple[str, ...]) -> np.ndarray:
    """Draw the key guide on a black panel. Cached, because it is the same for every frame."""
    scale = min(1.6, max(0.45, 1.3 * height / 1080))
    thickness = max(1, round(2 * scale))
    margin, line_height = int(24 * scale), int(62 * scale)
    lines = ("KEYS",) + keys
    width = max(cv2.getTextSize(text, _FONT, scale, thickness)[0][0] for text in lines) + 2 * margin
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    for row, text in enumerate(lines, start=1):
        colour = (0, 220, 255) if row == 1 else (255, 255, 255)
        cv2.putText(panel, text, (margin, row * line_height), _FONT, scale, colour, thickness)
    return panel


def add_key_guide(view, keys):
    """Return the dashboard with the operator keys listed in a panel left of the picture."""
    return np.hstack([_key_panel(view.shape[0], tuple(keys)), view])


def _fit_scale(text: str, scale: float, thickness: int, max_width: int) -> float:
    """Return ``scale``, made smaller in steps until the text fits in ``max_width`` pixels."""
    while scale > 0.3 and cv2.getTextSize(text, _FONT, scale, thickness)[0][0] > max_width:
        scale -= 0.05
    return scale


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
        parts.append(f"expected {expected}")
    if seen is not None:
        parts.append(f"seen {seen}")
    return " | ".join(parts)


def draw(
    frame,
    detections,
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
    large = w >= 1000  # camera frames; smaller video keeps smaller text
    label_scale, label_thickness = (1.1, 3) if large else (0.6, 2)
    status_bar_h = 56 if large else 34

    for x in (int(w * config.ZONE_LEFT_END), int(w * config.ZONE_RIGHT_START)):
        cv2.line(out, (x, 0), (x, h), (255, 255, 0), 3 if large else 1)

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
        cv2.rectangle(out, (x1, y1), (x2, y2), colour, 4 if large else 2)
        caption = f"{label} {conf:.2f}" + (f" {zone}" if zone else "")
        (text_w, text_h), _ = cv2.getTextSize(caption, _FONT, label_scale, label_thickness)
        label_x = max(0, min(x1, w - text_w - 5))  # keep the whole label in the picture
        label_y = max(y1 - 10, status_bar_h + text_h + 6)
        cv2.putText(out, caption, (label_x, label_y), _FONT, label_scale, colour, label_thickness)

    status = f"FPS {fps:.1f} | latency {latency_ms:.0f} ms | cam {camera_status} | voice {'OFF' if muted else 'ON'}"
    if checkpoint:
        status += f" | {_format_checkpoint_status(checkpoint)}"
    status_scale = _fit_scale(status, 1.15 if large else 0.5, 2, w - 20)
    cv2.rectangle(out, (0, 0), (w, status_bar_h), (0, 0, 0), -1)
    cv2.putText(out, status, (10, int(status_bar_h * 0.7)), _FONT, status_scale, (255, 255, 255), 2)

    banner = None
    banner_colour = (255, 255, 255)
    if checkpoint and checkpoint.get("text"):
        banner = checkpoint["text"]
        banner_colour = (0, 220, 255)
    elif last_message:
        banner = last_message

    if banner:
        banner_scale = 1.3 if large else 0.55
        thickness = 3 if large else 1
        lines = _wrap_banner(banner, max(w - 20, 100), banner_scale, thickness)
        line_h = int(28 * banner_scale / 0.75) + 8
        bar_h = max(40, len(lines) * line_h + 12)
        cv2.rectangle(out, (0, h - bar_h), (w, h), (0, 0, 0), -1)
        for idx, line in enumerate(lines):
            y = h - bar_h + (42 if large else 24) + idx * line_h
            cv2.putText(out, line, (10, min(y, h - (14 if large else 8))), _FONT, banner_scale, banner_colour, thickness)

    return out
