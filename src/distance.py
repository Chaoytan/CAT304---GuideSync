"""Rough distance rules. Rule-based, no machine learning.

`python main.py --distance` says the distances. The marker distance is also always used
to refuse a confirmation from too far away.

One camera cannot measure depth directly. Both rules use the same idea: a thing
of known size looks smaller when it is further away.

* Markers: every marker is printed at one known size, so the metres are fairly good:
  distance = focal length x printed size / size in the picture.
* Objects: we only know how big the objects in our own 3 m reference photos
  looked, so the metres are a rough estimate:
  distance = 3 m x box size at 3 m / box size now.
  The size is the box height. For a backpack it is the diagonal, which stays
  about the same when the backpack lies down. An object of another size, or a
  person who sits, gives a wrong estimate.
"""
from __future__ import annotations

import time
from math import hypot
from typing import Any, Callable, Optional

from src import config

EDGE_PX = 2.0  # a box this close to the picture edge may be cut off
FRESH_S = 1.0  # a marker distance older than this is not spoken any more
FULL_CUE_AGAIN_S = 15.0  # after this long without the cue, say all of it again
_FRAME_HEIGHT = config.INPUT_WIDTH * config.CAMERA_HEIGHT / config.CAMERA_WIDTH


def metres_phrase(distance_m: float, step: float) -> str:
    """Say a distance rounded to `step` metres, and give no number beyond the measured range."""
    if distance_m < 0.75:
        return "less than 1 metre"
    if distance_m >= config.MAX_DISTANCE_M + step / 2:
        return f"more than {config.MAX_DISTANCE_M:g} metres"
    rounded = max(1.0, round(distance_m / step) * step)
    return f"about {rounded:g} metre{'' if rounded == 1 else 's'}"


def object_distance(class_name: str, box_xyxy: Any) -> Optional[tuple[float, str]]:
    """Return (metres for sorting, words) for one object, or None when it cannot be estimated.

    A box cut off by the picture edge is smaller than the object looks, which
    would make the object seem further away. Then the nearer of the height and
    width estimates is used, and "more than 3 metres" is never said.
    """
    name = class_name.lower()
    if name not in config.OBJECT_WIDTH_AT_3_M or box_xyxy is None:
        return None
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    width, height = x2 - x1, y2 - y1
    if width <= 0 or height <= 0:
        return None
    if name in config.OBJECT_DIAGONAL_AT_3_M:
        metres = 3.0 * config.OBJECT_DIAGONAL_AT_3_M[name] / hypot(width, height)
    else:
        metres = 3.0 * config.OBJECT_HEIGHT_AT_3_M[name] / height
    cut_off = (min(x1, y1) <= EDGE_PX or x2 >= config.INPUT_WIDTH - EDGE_PX or y2 >= _FRAME_HEIGHT - EDGE_PX)
    if cut_off:
        metres = min(metres, 3.0 * config.OBJECT_WIDTH_AT_3_M[name] / width)
    words = metres_phrase(metres, step=1.0)
    return None if cut_off and words.startswith("more") else (metres, words)


def marker_distance_m(size_ratio: float, marker_size_m: float) -> float:
    """Return the distance to a marker whose side is `size_ratio` of the picture width."""
    return config.MARKER_FOCAL_RATIO * marker_size_m / size_ratio


def nearest_marker_m(checkpoint: dict[str, Any], size_ratios: dict[int, float], marker_size_m: float) -> Optional[float]:
    """Return the distance to the nearest marker that a route event is about, or None."""
    sizes = [size_ratios[i] for i in checkpoint["seen"] if i in size_ratios]
    return marker_distance_m(max(sizes), marker_size_m) if sizes else None


def mark_too_far(checkpoint: dict[str, Any], size_ratios: dict[int, float], marker_size_m: float) -> None:
    """Set checkpoint["too_far"] when the marker can be used, but only from closer."""
    metres = nearest_marker_m(checkpoint, size_ratios, marker_size_m)
    checkpoint["too_far"] = (checkpoint["status"] in ("expected_visible", "choice_visible")
                             and metres is not None and metres > config.MARKER_CONFIRM_MAX_M)


class MarkerDistance:
    """Keeps the newest marker distance, so that speech uses it and not an old one.

    A route cue takes several seconds to say. The distance is therefore said
    first, and is looked up at the moment the voice starts. When the same cue
    comes again soon, only the new distance is said; "repeat" gives the full cue.
    """

    def __init__(self, marker_size_m: float, clock: Callable[[], float] = time.monotonic) -> None:
        self._marker_size_m = marker_size_m
        self._clock = clock
        self._seen: tuple[str, float, float] = ("", 0.0, 0.0)  # cue, metres, time
        self._said: tuple[str, float] = ("", 0.0)  # cue, time

    def update(self, checkpoint: dict[str, Any], size_ratios: dict[int, float]) -> None:
        """Add the distance of the nearest seen marker to a route event."""
        metres = nearest_marker_m(checkpoint, size_ratios, self._marker_size_m)
        if metres is None:
            return
        checkpoint["distance_m"] = metres
        cue = checkpoint.get("text")
        if cue:
            self._seen = (cue, metres, self._clock())
            checkpoint["repeat_text"] = cue  # an old distance must not be repeated
            checkpoint["live_text"] = lambda: self._words_now(cue)

    def reset(self) -> None:
        """Say the full cue again next time, e.g. after a camera loss or route reset."""
        self._said = ("", 0.0)

    def _words_now(self, cue: str) -> str:
        """Return what to say for this cue. Called by the speech thread just before speaking."""
        now = self._clock()
        said_cue, said_at = self._said
        self._said = (cue, now)
        seen_cue, metres, seen_at = self._seen
        if seen_cue != cue or now - seen_at > FRESH_S:
            return cue  # the marker is out of view, so its distance is not known any more
        distance = f"Marker {metres_phrase(metres, step=0.5)} away."
        if said_cue == cue and now - said_at < FULL_CUE_AGAIN_S:
            return distance
        return f"{distance} {cue}"
