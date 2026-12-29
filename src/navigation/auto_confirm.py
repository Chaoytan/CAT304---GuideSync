"""Confirms a checkpoint by itself when the wearer has been near the right marker for a moment."""
from __future__ import annotations

from typing import Any, Mapping, Optional

from src import config


class AutoConfirm:
    """Watches the route events of the camera frames.

    Only the next marker on the route counts, and only within the confirm distance.
    A junction is never confirmed here: the wearer chooses left or right.
    While muted nothing counts, because the wearer would not hear the instruction.
    """

    def __init__(self, hold_s: Optional[float] = config.AUTO_CONFIRM_S) -> None:
        self._hold_s = hold_s  # None = off
        self._marker: Optional[int] = None
        self._since = self._last_seen = 0.0

    @property
    def counting(self) -> bool:
        """True while the wearer is near the right marker and the time is running."""
        return self._marker is not None

    def update(self, checkpoint: Optional[Mapping[str, Any]], muted: bool, now: float) -> bool:
        """Take one route event; return True when its marker should be confirmed now."""
        if self._hold_s is None:
            return False
        near = (checkpoint is not None and checkpoint["status"] == "expected_visible"
                and not checkpoint.get("too_far") and not muted)
        if near:
            if self._marker != checkpoint["expected"]:
                self._marker, self._since = checkpoint["expected"], now
            self._last_seen = now
            if now - self._since >= self._hold_s:
                self.reset()
                return True
        elif muted or now - self._last_seen > config.AUTO_CONFIRM_GAP_S:
            self.reset()
        return False

    def reset(self) -> None:
        """Start counting again, e.g. after a camera loss or a route reset."""
        self._marker = None
