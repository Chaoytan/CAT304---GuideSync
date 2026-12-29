"""Team dashboard (OpenCV window; the wearer hears speech only).

Layout: status, route progress and keys in a panel on the left, the camera
picture on the right, and the latest speech in a bar below the picture. Only
detection labels, zone captions, the camera-lost notice and the summary pop-up
are drawn on the picture itself.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src import config
from src.navigation.step_route import in_words
from src.obstacle_analyzer import PRIORITY_RANK, get_priority
from src.session_store import Analysis, History
from src.zones import zone_lines


def _bgr(hex_colour: str) -> tuple[int, int, int]:
    """Convert 'RRGGBB' to an OpenCV colour."""
    r, g, b = bytes.fromhex(hex_colour)
    return b, g, r


BACKGROUND = _bgr("16191F")
SURFACE = _bgr("20252E")
BORDER = _bgr("3A4250")
TEXT = _bgr("F1F4F8")
MUTED_TEXT = _bgr("9AA4B2")
DISABLED = _bgr("5B6472")
ACCENT = _bgr("2DD4BF")
WARNING = _bgr("FF9F43")
ERROR = _bgr("E5484D")  # only for problems, never for ordinary detections
PRIORITY_COLOURS = {
    "high": _bgr("FFD43B"),
    "medium": _bgr("4CC9F0"),
    "low": _bgr("C3CAD5"),
}

WINDOW_SIZE = (1920, 1080)  # size when full screen is off; the operator can resize the window
MIN_PICTURE_HEIGHT = 720  # smaller video is enlarged, so the text stays readable
MAX_ROUTE_ROWS = 6
_FONT_FILES = {False: ("segoeui.ttf", "DejaVuSans.ttf"), True: ("segoeuib.ttf", "DejaVuSans-Bold.ttf")}


class Key(NamedTuple):
    """One line of the key guide."""

    letters: str  # each letter is one key
    label: str
    needs_status: str = ""  # checkpoint status in which the key works; empty = always


GENERAL_KEYS = (
    Key("m", "Mute / unmute"), Key("v", "Repeat message"), Key("s", "Summary"), Key("a", "Session analysis"),
    Key("f", "Full screen on / off"),
    Key("q", "Quit"),
)
ROUTE_KEYS = (Key("c", "Confirm checkpoint", "expected_visible"), Key("x", "Reset route"))
CHOICE_KEYS = {"left": "l", "centre": "e", "right": "r"}
LOUNGE_KEYS = (Key("ler", "Left / centre / right", "choice_visible"),)


def open_window(name: str) -> None:
    """Open the dashboard window in full screen."""
    cv2.namedWindow(name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(name, *WINDOW_SIZE)
    toggle_full_screen(name)


def toggle_full_screen(name: str) -> None:
    """Switch between full screen and a normal, resizable window."""
    full = cv2.getWindowProperty(name, cv2.WND_PROP_FULLSCREEN) == cv2.WINDOW_FULLSCREEN
    cv2.setWindowProperty(name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL if full else cv2.WINDOW_FULLSCREEN)


def fit_to_size(view: np.ndarray, width: int, height: int) -> np.ndarray:
    """Scale the dashboard to a window size without stretching it; the rest stays dark."""
    h, w = view.shape[:2]
    scale = min(width / w, height / h)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    out = np.empty((height, width, 3), dtype=np.uint8)
    cv2.rectangle(out, (0, 0), (width, height), BACKGROUND, -1)
    x, y = (width - new_w) // 2, (height - new_h) // 2
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    out[y:y + new_h, x:x + new_w] = cv2.resize(view, (new_w, new_h), interpolation=method)
    return out


def show(name: str, view: np.ndarray) -> None:
    """Show the dashboard, scaled here because OpenCV's own window scaling is rough and may stretch it."""
    try:
        _, _, width, height = cv2.getWindowImageRect(name)
    except cv2.error:  # the window was closed; imshow opens it again
        width = height = 0
    cv2.imshow(name, fit_to_size(view, width, height) if min(width, height) >= 100 else view)


def keys_for_route(route_mode: str) -> tuple[Key, ...]:
    """Return the keys that apply to the chosen --route option."""
    if route_mode == "lounge":
        return ROUTE_KEYS + LOUNGE_KEYS + GENERAL_KEYS
    if route_mode == "basic":
        return ROUTE_KEYS + GENERAL_KEYS
    return GENERAL_KEYS


# ---------- Text ----------

@lru_cache(maxsize=64)
def _font(size: int, bold: bool):
    for name in _FONT_FILES[bold]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size)


def _text_width(text: str, size: int, bold: bool = False) -> int:
    return int(np.ceil(_font(size, bold).getlength(text)))


@lru_cache(maxsize=512)
def _text_mask(text: str, size: int, bold: bool) -> np.ndarray:
    """Draw text once as an opacity mask (0 to 1); cached, because most text repeats every frame."""
    font = _font(size, bold)
    ascent, descent = font.getmetrics()
    mask = Image.new("L", (max(1, _text_width(text, size, bold)), ascent + descent))
    ImageDraw.Draw(mask).text((0, 0), text, font=font, fill=255)
    return np.asarray(mask, dtype=np.float32)[..., None] / 255


def _surface(height: int, width: int) -> np.ndarray:
    """Return an empty panel in the background colour (cv2 fills much faster than NumPy)."""
    image = np.empty((height, width, 3), dtype=np.uint8)
    cv2.rectangle(image, (0, 0), (width, height), SURFACE, -1)
    return image


def _put(image: np.ndarray, text: str, x: int, middle: int, size: int, colour, bold: bool = False) -> None:
    """Draw text starting at ``x`` and vertically centred on ``middle``."""
    mask = _text_mask(text, size, bold)
    y = middle - mask.shape[0] // 2
    top, left = max(0, -y), max(0, -x)
    area = image[max(0, y):max(0, y + mask.shape[0]), max(0, x):max(0, x + mask.shape[1])]
    mask = mask[top:top + area.shape[0], left:left + area.shape[1]]
    if mask.size:
        area[:] = area + (np.array(colour, dtype=np.float32) - area) * mask


def _shorten(text: str, size: int, max_width: int, bold: bool = False) -> str:
    """Cut text that is too wide and end it with '...'."""
    if _text_width(text, size, bold) <= max_width:
        return text
    while text and _text_width(text + "...", size, bold) > max_width:
        text = text[:-1]
    return text.rstrip() + "..."


def _wrap(text: str, size: int, max_width: int, max_lines: int, bold: bool = False) -> list[str]:
    """Split text into lines that fit; the last line is shortened if there is too much text."""
    lines: list[str] = []
    for word in text.split():
        if lines and _text_width(f"{lines[-1]} {word}", size, bold) <= max_width:
            lines[-1] += f" {word}"
        else:
            lines.append(word)
    if len(lines) > max_lines:
        lines[max_lines - 1:] = [" ".join(lines[max_lines - 1:])]
    return [_shorten(line, size, max_width, bold) for line in lines]


# ---------- Camera picture ----------

def _scale_box(box, scale: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(round(v * scale)) for v in box)
    return x1, y1, x2, y2


def _overlaps(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place_label(box, size: tuple[int, int], picture: tuple[int, int], taken) -> tuple[int, int, int, int]:
    """Find a free place for a label: above the box, inside its top, below it, then further down."""
    (x1, y1, _, y2), (w, h), (picture_w, picture_h) = box, size, picture
    x = max(0, min(x1, picture_w - w))
    last_y = max(0, picture_h - h)
    candidates = [y1 - h, y1, y2, *range(max(0, y1), last_y, h)]
    places = [(x, y, x + w, y + h) for y in (max(0, min(y, last_y)) for y in candidates)]
    return next((p for p in places if not any(_overlaps(p, t) for t in taken)), places[0])


def _draw_zones(picture: np.ndarray, s: float) -> None:
    """Draw faint borders of the centre zone for near and far objects, with the zone names at the bottom."""
    h, w = picture.shape[:2]

    def caption(name: str, x: int, middle: int, size: int) -> None:
        _put(picture, name, x + 2, middle + 2, size, (0, 0, 0), True)  # shadow, for bright pictures
        _put(picture, name, x, middle, size, TEXT, True)

    lines = zone_lines()
    for distance, borders in lines:
        for x in (int(w * f) for f in borders):
            line = picture[:, x:x + max(1, round(2 * s))]
            line[:] = cv2.addWeighted(line, 0.6, np.full_like(line, 255), 0.4, 0)
            if distance:
                caption(distance, x + round(8 * s), h - round(64 * s), round(20 * s))
    start, end = (int(w * f) for f in lines[0][1])  # the names go around the widest centre zone
    size = round(24 * s)
    for name, left, right in (("LEFT", 0, start), ("CENTRE", start, end), ("RIGHT", end, w)):
        caption(name, (left + right - _text_width(name, size, True)) // 2, h - round(26 * s), size)


def _draw_detections(picture: np.ndarray, detections: Iterable, box_scale: float, s: float,
                     distance: Callable | None = None) -> None:
    """Draw every box, then the labels on top, most important class first."""
    h, w = picture.shape[:2]
    size, pad = round(30 * s), round(10 * s)
    ordered = sorted(detections, key=lambda d: PRIORITY_RANK[get_priority(d.class_name)], reverse=True)
    boxes = [_scale_box(d.box_xyxy, box_scale) for d in ordered]
    colours = [PRIORITY_COLOURS[get_priority(d.class_name)] for d in ordered]
    for box, colour in reversed(list(zip(boxes, colours))):
        cv2.rectangle(picture, box[:2], box[2:], colour, max(2, round(4 * s)))

    taken: list[tuple[int, int, int, int]] = []
    for d, box, colour in zip(ordered, boxes, colours):
        text = f"{d.class_name.capitalize()} {d.confidence:.2f} {d.zone}"
        if distance is not None:
            known = distance(d.class_name, d.box_xyxy)
            text += f", {known[1]}" if known else ""
        label_size = (_text_width(text, size, True) + 2 * pad, round(42 * s))
        x1, y1, x2, y2 = place = _place_label(box, label_size, (w, h), taken)
        taken.append(place)
        cv2.rectangle(picture, (x1, y1), (x2 - 1, y2 - 1), colour, -1)
        _put(picture, text, x1 + pad, (y1 + y2) // 2, size, BACKGROUND, True)


def _draw_camera_lost(picture: np.ndarray, s: float) -> None:
    """Dim the frozen picture and say clearly that it is not live."""
    h, w = picture.shape[:2]
    cv2.convertScaleAbs(picture, picture, 0.3)
    title, note = "CAMERA LOST", "This picture is frozen. Trying to reconnect."
    title_size, note_size = round(72 * s), round(32 * s)
    half_w = min(w, max(_text_width(title, title_size, True), _text_width(note, note_size)) + round(100 * s)) // 2
    half_h, cx, cy = round(100 * s), w // 2, h // 2
    cv2.rectangle(picture, (cx - half_w, cy - half_h), (cx + half_w, cy + half_h), ERROR, -1)
    _put(picture, title, cx - _text_width(title, title_size, True) // 2, cy - round(28 * s), title_size, TEXT, True)
    _put(picture, note, cx - _text_width(note, note_size) // 2, cy + round(50 * s), note_size, TEXT)


def draw_picture(frame: np.ndarray, detections: Iterable, width: int, height: int, *, camera_status: str = "ok",
                 distance: Callable | None = None, detector_width: int = config.INPUT_WIDTH) -> np.ndarray:
    """Return only the camera picture with its labels, as big as fits in width x height. The frame is not changed."""
    h, w = frame.shape[:2]
    scale = min(width / w, height / h)
    w, h = max(1, round(w * scale)), max(1, round(h * scale))
    picture = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    s = min(1.4, max(0.6, h / 1080))
    if camera_status == "ok":
        _draw_zones(picture, s)
        _draw_detections(picture, detections, w / detector_width, s, distance)
    else:
        _draw_camera_lost(picture, s)
    return picture


# ---------- Panel and message bar ----------

def choices(checkpoint: dict | None) -> tuple[str, ...]:
    """Return the sides that a visible junction offers; the original lounge route has left and right."""
    return (checkpoint or {}).get("choices", ("left", "right"))


def usable_status(checkpoint: dict | None, muted: bool) -> str:
    """Return the checkpoint status, or why C, L, E and R do nothing now although the marker is visible."""
    status = checkpoint.get("status", "") if checkpoint else ""
    if status in ("expected_visible", "choice_visible"):
        if checkpoint.get("too_far"):
            return "too_far"
        if muted:
            return "muted"
    return status


def route_hint(checkpoint: dict | None, muted: bool = False) -> tuple[str, tuple[int, int, int]]:
    """Explain the checkpoint status in plain words, with a colour."""
    status = usable_status(checkpoint, muted)
    expected = checkpoint.get("expected") if checkpoint else None
    looking = f"Looking for marker {expected}" if expected is not None else "Looking for the junction markers"
    hints = {
        "expected_visible": ("Marker visible: " + ("press C" if config.AUTO_CONFIRM_S is None else "confirming..."), ACCENT),
        "confirmed": ("Checkpoint confirmed", ACCENT),
        "choice_visible": (f"Junction visible: press {in_words([CHOICE_KEYS[side].upper() for side in choices(checkpoint)])}", ACCENT),
        "too_far": ("Marker visible but too far: move closer", WARNING),
        "muted": ("Marker visible: press M to unmute first", WARNING),
        "branch_selected": ("Branch selected", ACCENT),
        "complete": ("Route complete", ACCENT),
        "not_visible": (looking, MUTED_TEXT),
        "already_confirmed": (f"Already confirmed. {looking}", MUTED_TEXT),
        "partial_junction": ("Not all junction markers visible", WARNING),
        "ambiguous": ("Several markers equally close: move closer to one", WARNING),
        "unknown": ("This marker is not on the route", WARNING),
        "out_of_order": (f"Not the next marker. {looking}", WARNING),
    }
    return hints.get(status, ("Waiting for the camera", MUTED_TEXT))


def marker_ids(checkpoint: dict | None) -> str:
    """Return the expected and seen marker IDs, for checking the route."""
    if not checkpoint:
        return ""
    seen = ", ".join(map(str, checkpoint.get("seen") or [])) or "none"
    expected = checkpoint.get("expected")
    return f"Seen: {seen}" if expected is None else f"Expected: {expected}   Seen: {seen}"


def visible_steps(progress: Sequence[tuple[str, str]]) -> Sequence[tuple[str, str]]:
    """Return at most MAX_ROUTE_ROWS steps, keeping the current one in view."""
    done = sum(state == "done" for _, state in progress)
    start = max(0, min(done - MAX_ROUTE_ROWS // 2, len(progress) - MAX_ROUTE_ROWS))
    return progress[start:start + MAX_ROUTE_ROWS]


def _draw_step_icon(panel: np.ndarray, x: int, y: int, state: str, s: float) -> None:
    """Draw a tick (done), a filled dot (current) or an empty circle (to do)."""
    line = max(1, round(3 * s))
    if state == "done":
        tick = np.array([(x - 9 * s, y), (x - 2 * s, y + 7 * s), (x + 10 * s, y - 8 * s)], dtype=np.int32)
        cv2.polylines(panel, [tick], False, ACCENT, line, cv2.LINE_AA)
    elif state == "current":
        cv2.circle(panel, (x, y), round(9 * s), ACCENT, -1, cv2.LINE_AA)
    else:
        cv2.circle(panel, (x, y), round(8 * s), DISABLED, line, cv2.LINE_AA)


@lru_cache(maxsize=4)
def _panel(height: int, s: float, camera_status: str, muted: bool, voice_failed: bool, route_mode: str,
           progress: tuple[tuple[str, str], ...], hint: tuple, marker_ids: str, status: str) -> np.ndarray:
    """Draw the left panel. Cached, because it rarely changes from one frame to the next."""
    def px(value: float) -> int:
        return round(value * s)

    width, left = px(460), px(32)
    inner = width - 2 * left
    panel = _surface(height, width)
    panel[:, -max(1, px(2)):] = BORDER

    _put(panel, "GuideSync", left, px(48), px(44), TEXT, True)
    camera_ok = camera_status == "ok"
    voice = ("Voice not working", ERROR) if voice_failed else ("Voice muted", WARNING) if muted else ("Voice on", ACCENT)
    for y, text, colour in (
        (px(108), "Camera OK" if camera_ok else f"Camera {camera_status}", ACCENT if camera_ok else ERROR),
        (px(150), *voice),
    ):
        cv2.circle(panel, (left + px(9), y), px(9), colour, -1, cv2.LINE_AA)
        _put(panel, text, left + px(34), y, px(30), TEXT, colour is not ACCENT)

    y = px(214)
    if progress:
        done = sum(state == "done" for _, state in progress)
        _put(panel, f"ROUTE   {done} of {len(progress)} done", left, y, px(24), MUTED_TEXT, True)
        for name, state in visible_steps(progress):
            y += px(42)
            _draw_step_icon(panel, left + px(10), y, state, s)
            colour = TEXT if state == "current" else MUTED_TEXT
            name = _shorten(name, px(30), inner - px(34), state == "current")
            _put(panel, name, left + px(34), y, px(30), colour, state == "current")
        y += px(10)
        for line in _wrap(hint[0], px(27), inner, 2, True):
            y += px(36)
            _put(panel, line, left, y, px(27), hint[1], True)
        y += px(36)
        _put(panel, _shorten(marker_ids, px(24), inner), left, y, px(24), MUTED_TEXT)
        y += px(60)

    _put(panel, "KEYS", left, y, px(24), MUTED_TEXT, True)
    for key in keys_for_route(route_mode):
        y += px(46)
        works = not key.needs_status or key.needs_status == status
        x = left
        for letter in key.letters.upper():
            highlighted = works and bool(key.needs_status)
            cap = ((x, y - px(18)), (x + px(36), y + px(18)))
            cv2.rectangle(panel, *cap, ACCENT if highlighted else BORDER, -1 if works else max(1, px(2)))
            colour = BACKGROUND if highlighted else TEXT if works else DISABLED
            _put(panel, letter, x + (px(36) - _text_width(letter, px(26), True)) // 2, y, px(26), colour, True)
            x += px(44)
        _put(panel, key.label, x + px(8), y, px(28), TEXT if works else DISABLED)

    return panel


@lru_cache(maxsize=4)
def _message_bar(height: int, width: int, title: str, message: str, cooldowns: tuple[tuple[str, int], ...],
                 s: float) -> np.ndarray:
    """Draw the bar below the picture, with the message on at most two lines. Cached like the panel."""
    bar = _surface(height, width)
    bar[:max(1, round(2 * s))] = BORDER
    left, size = round(28 * s), round(40 * s)
    small, middle = round(22 * s), round(26 * s)
    _put(bar, title, left, middle, small, ACCENT if title == "SPEAKING NOW" else MUTED_TEXT, True)
    x = left + _text_width(title, small, True) + round(60 * s)
    for i, (name, seconds) in enumerate(cooldowns):
        text = f"{name.capitalize()} {seconds} s"
        lead = "COOLDOWN" if i == 0 else ""
        lead_width = _text_width(lead, small, True) + round(20 * s) if lead else 0
        if x + lead_width + _text_width(text, small, True) > width - left:
            break  # no room for more on a narrow picture
        _put(bar, lead or " ", x, middle, small, MUTED_TEXT, True)
        _put(bar, text, x + lead_width, middle, small, WARNING, True)
        x += lead_width + _text_width(text, small, True) + round(28 * s)
    for row, line in enumerate(_wrap(message, size, width - 2 * left, 2)):
        _put(bar, line, left, round((68 + 48 * row) * s), size, TEXT)
    return bar


@lru_cache(maxsize=2)
def _summary_popup(max_width: int, max_height: int, text: str, recent: tuple[tuple[str, str], ...], s: float) -> np.ndarray:
    """Draw the summary, one object per line, and below it the recent messages that still fit."""
    def px(value: float) -> int:
        return round(value * s)

    pad, size, small = px(40), px(40), px(28)
    width = min(max_width, px(1200))
    inner = width - 2 * pad
    sentences = [f"{part.rstrip('.')}." for part in text.split(". ") if part]
    rows = [("SUMMARY   (press S to close)", px(24), MUTED_TEXT, True, px(44))]
    rows += [(line, size, TEXT, False, px(54)) for part in sentences for line in _wrap(part, size, inner, 3)]
    if recent:
        rows.append(("SPOKEN RECENTLY", px(24), MUTED_TEXT, True, px(76)))
    for spoken_at, message in recent:
        lines = _wrap(f"{spoken_at}   {message}", small, inner, 3)
        if sum(row[4] for row in rows) + len(lines) * px(40) + 2 * pad > max_height:
            break
        rows += [(line, small, TEXT, False, px(40)) for line in lines]

    popup = _surface(min(max_height, sum(row[4] for row in rows) + 2 * pad), width)
    y = pad - px(22)
    for line, line_size, colour, bold, row_height in rows:
        y += row_height
        _put(popup, line, pad, y - px(12), line_size, colour, bold)
    cv2.rectangle(popup, (0, 0), (width - 1, popup.shape[0] - 1), ACCENT, max(2, px(3)))
    return popup


def time_words(seconds: float | None) -> str:
    """Return e.g. "2 min 14 s"."""
    if seconds is None:
        return "-"
    minutes, rest = divmod(round(seconds), 60)
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"


def analysis_rows(now: Analysis, before: History) -> list[tuple[str, str, str]]:
    """Return (label, this session, earlier sessions) in words. Also used by scripts/report.py."""
    def number(value: float | None, unit: str, digits: int = 0) -> str:
        return "-" if value is None else f"{value:.{digits}f} {unit}"

    def share(count: int) -> str:
        return f"{count} of {before.sessions} sessions" if before.sessions else "-"

    rows = [("Session time", time_words(now.duration_s), time_words(before.duration_s))]
    if now.completed is not None:
        rows += [
            ("Route time", time_words(now.route_time_s), time_words(before.route_time_s)),
            ("Checkpoints", f"{now.done} of {now.total}" + (" (completed)" if now.completed else ""),
             f"{share(before.completed)} completed" if before.sessions else "-"),
            ("Wrong branch", str(now.wrong_turns), share(before.wrong_turn_sessions)),
            ("Refused: too far", str(now.too_far), ""),
        ]
    return rows + [
        ("Speech delay", number(now.delay_s, "s", 1), number(before.delay_s, "s", 1)),
        ("Speech", f"{now.spoken} spoken, {now.interrupted} cut off, {now.failed} failed", ""),
        ("Speed", number(now.fps, "FPS"), number(before.fps, "FPS")),
        ("Detection time", number(now.detection_ms, "ms"), number(before.detection_ms, "ms")),
        ("Camera lost", str(now.camera_lost), share(before.camera_lost_sessions)),
    ]


@lru_cache(maxsize=2)
def _analysis_popup(max_width: int, max_height: int, analysis: tuple, not_saved: bool, s: float) -> np.ndarray:
    """Draw the results of this session beside the average of the earlier ones."""
    def px(value: float) -> int:
        return round(value * s)

    pad, size, small = px(40), px(30), px(24)
    width = min(max_width, px(1300))
    inner = width - 2 * pad
    second, third = pad + round(inner * 0.27), pad + round(inner * 0.68)
    popup = _surface(max_height, width)
    y = pad
    _put(popup, "SESSION ANALYSIS   (press A to close)", pad, y, small, MUTED_TEXT, True)
    if not analysis:
        y += px(60)
        _put(popup, "The session database is not working." if not_saved else "Loading...", pad, y, size, TEXT)
    else:
        now, before = analysis
        y += px(58)
        _put(popup, "THIS SESSION", second, y, small, ACCENT, True)
        earlier = f"LAST {before.sessions}, SAME ROUTE" if before.sessions else "NO EARLIER SESSIONS"
        _put(popup, _shorten(earlier, small, width - third - pad // 2, True), third, y, small, MUTED_TEXT, True)
        for label, mine, others in analysis_rows(now, before):
            y += px(46)
            _put(popup, label, pad, y, size, MUTED_TEXT)
            _put(popup, _shorten(mine, size, third - second - px(12)), second, y, size, TEXT)
            _put(popup, _shorten(others, size, width - third - pad // 2), third, y, size, MUTED_TEXT)
        if now.legs:
            y += px(64)
            _put(popup, "TIME TO REACH EACH CHECKPOINT, FROM THE ONE BEFORE", pad, y, small, MUTED_TEXT, True)
            longest = max(seconds for _, seconds in now.legs) or 1
            for name, seconds in now.legs[-5:]:
                y += px(44)
                _put(popup, _shorten(name, size, second - pad + px(60)), pad, y, size, TEXT)
                bar_start, bar_space = second + px(80), third - second
                bar = max(px(4), round(bar_space * seconds / longest))
                cv2.rectangle(popup, (bar_start, y - px(11)), (bar_start + bar, y + px(11)), ACCENT, -1)
                _put(popup, time_words(seconds), bar_start + bar + px(16), y, size, TEXT)
        if now.announced:
            y += px(64)
            words = "     ".join(f"{name.capitalize()} {count}" for name, count in now.announced)
            _put(popup, "TIMES SPOKEN", pad, y, small, MUTED_TEXT, True)
            _put(popup, _shorten(words, size, width - second - pad), second, y, size, TEXT)
    popup = popup[:min(max_height, y + pad)].copy()
    cv2.rectangle(popup, (0, 0), (width - 1, popup.shape[0] - 1), ACCENT, max(2, px(3)))
    return popup


def draw(
    frame: np.ndarray,
    detections: Iterable,
    *,
    fps: float = 0.0,
    latency_ms: float = 0.0,
    muted: bool = False,
    voice_failed: bool = False,
    checkpoint: dict | None = None,
    camera_status: str = "ok",
    message: str = "",
    speaking: bool = False,
    cooldowns: Iterable[tuple[str, int]] = (),
    summary: tuple[str, Iterable[tuple[str, str]]] | None = None,
    route_mode: str = "none",
    progress: Iterable[tuple[str, str]] = (),
    detector_width: int = config.INPUT_WIDTH,
    distance: Callable | None = None,
    analysis: tuple | None = None,
    not_saved: bool = False,
) -> np.ndarray:
    """Return the complete dashboard for one camera frame, without changing the frame.

    `analysis` is (this session, earlier sessions), empty while it is being worked out, or None when closed.
    """
    h, w = frame.shape[:2]
    if h < MIN_PICTURE_HEIGHT:
        w, h = round(w * MIN_PICTURE_HEIGHT / h), MIN_PICTURE_HEIGHT
        frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR)
    s = min(1.4, h / 1080)  # sizes in this file are for a 1080-pixel-high picture
    height = h + round(144 * s)

    panel = _panel(
        height, s, camera_status, muted, voice_failed, route_mode,
        tuple(progress), route_hint(checkpoint, muted), marker_ids(checkpoint),
        usable_status(checkpoint, muted),
    )
    left = panel.shape[1]
    view = np.empty((height, left + w, 3), dtype=np.uint8)
    view[:, :left] = panel
    speed = f"{fps:.0f} FPS     {latency_ms:.0f} ms"
    if checkpoint and checkpoint.get("distance_m"):
        speed += f"     Marker {checkpoint['distance_m']:.1f} m"
    _put(view, speed, round(32 * s), height - round(34 * s), round(24 * s), MUTED_TEXT)
    if not_saved:
        _put(view, "Session is not saved", round(32 * s), height - round(68 * s), round(24 * s), ERROR, True)
    picture = view[:h, left:]
    picture[:] = frame

    if camera_status == "ok":
        _draw_zones(picture, s)
        _draw_detections(picture, detections, w / detector_width, s, distance)
        if summary is not None or analysis is not None:
            margin = round(40 * s)
            if summary is not None:  # it was asked for last, and closes by itself
                popup = _summary_popup(w - 2 * margin, h - 2 * margin, summary[0], tuple(summary[1]), s)
            else:
                popup = _analysis_popup(w - 2 * margin, h - 2 * margin, analysis, not_saved, s)
            x, y = (w - popup.shape[1]) // 2, (h - popup.shape[0]) // 2
            picture[y:y + popup.shape[0], x:x + popup.shape[1]] = popup
    else:
        _draw_camera_lost(picture, s)

    title = "SPEAKING NOW" if speaking else "LAST SPOKEN"
    view[h:, left:] = _message_bar(height - h, w, title, message or "Nothing yet", tuple(cooldowns), s)
    return view
