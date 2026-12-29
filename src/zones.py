"""The one rule for "left", "centre" and "right", shared by detection, speech and navigation.

"centre" means in the walking path, "left" and "right" mean beside it. The path is
equally wide everywhere, so in the picture it is wide for a near object and narrow for
a far one. The distance is the rough estimate from the box size (distance.py). It is
used instead of the place where the object touches the floor, because the camera is on
glasses: it tilts with the head, and sees the floor only from about 2.7 m away.
"""
from __future__ import annotations

from typing import Sequence

from src import config
from src.distance import object_distance


def zone_for_box(
    box_xyxy: Sequence[float],
    frame_width: float,
    left_end: float = config.ZONE_LEFT_END,
    right_start: float = config.ZONE_RIGHT_START,
) -> str:
    """Return "left", "centre" or "right" from the horizontal box centre.

    A box that covers the whole centre zone is always "centre": it is in the way.
    `left_end` and `right_start` are fractions of the frame width.
    """
    x1, _, x2, _ = box_xyxy
    if x1 <= left_end * frame_width and x2 >= right_start * frame_width:
        return "centre"
    centre = (x1 + x2) / 2 / frame_width
    if centre < left_end:
        return "left"
    if centre < right_start:
        return "centre"
    return "right"


def path_borders(distance_m: float) -> tuple[float, float]:
    """Return where the walking path starts and ends at this distance, as fractions of the frame width.

    Beyond the measured range the path stays as wide as at its end. Otherwise a small
    turn of the head would move a far object from one zone to another.
    """
    half = config.PATH_HALF_WIDTH_M * config.MARKER_FOCAL_RATIO / min(distance_m, config.MAX_DISTANCE_M)
    half = min(half, 0.45)
    return 0.5 - half, 0.5 + half


def zone_for_object(class_name: str, box_xyxy: Sequence[float], frame_width: float) -> str:
    """Return the zone of one object, from the walking path at its estimated distance.

    The fixed zones are used when the distance is not known, or when
    PATH_HALF_WIDTH_M is None.
    """
    if config.PATH_HALF_WIDTH_M is not None:
        scale = config.INPUT_WIDTH / frame_width  # the size rules are for the detector's frame
        known = object_distance(class_name, [v * scale for v in box_xyxy])
        if known is not None:
            return zone_for_box(box_xyxy, frame_width, *path_borders(known[0]))
    return zone_for_box(box_xyxy, frame_width)


def zone_lines() -> list[tuple[str, tuple[float, float]]]:
    """Return the centre zone borders to draw, with a caption: the path at 1 m and at 3 m."""
    if config.PATH_HALF_WIDTH_M is None:
        return [("", (config.ZONE_LEFT_END, config.ZONE_RIGHT_START))]
    return [(f"{metres:g} m", path_borders(metres)) for metres in (1.0, config.MAX_DISTANCE_M)]
