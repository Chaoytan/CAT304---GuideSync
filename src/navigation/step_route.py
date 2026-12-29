"""A route made in the app: a list of steps, with a left, centre and right path after a junction.

Every step has a path: "" for everyone, or "left", "centre" or "right" for a wearer who chose
that side. A step for everyone that is followed by such steps is a junction; it offers the sides
that have a step there, so a T-junction can do without one of them. After the last step of a side, the route goes on with the next step for everyone.

A step can have several markers, which must be seen together. A step without a marker is
reached at once: its messages are said right after the message of the step before.
"""
from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple, Optional, Sequence

SIDES = ("left", "centre", "right")


class Step(NamedTuple):
    """One step of a route. None as a message = nothing is said at that moment."""

    name: str
    path: str  # "", "left", "centre" or "right"
    markers: tuple[int, ...]
    seen: Optional[str]  # said when the markers are seen
    confirmed: Optional[str]  # said after confirming, or after choosing at a junction


def is_junction(steps: Sequence[Step], index: int) -> bool:
    """True when the wearer has to choose a side at this step."""
    return not steps[index].path and index + 1 < len(steps) and bool(steps[index + 1].path)


def choices(steps: Sequence[Step], junction: int) -> tuple[str, ...]:
    """Return the sides that a junction offers, from left to right; () for an ordinary step."""
    if not is_junction(steps, junction):
        return ()
    end = next((i for i in range(junction + 1, len(steps)) if not steps[i].path), len(steps))
    used = {step.path for step in steps[junction + 1:end]}
    return tuple(side for side in SIDES if side in used)


def in_words(sides: Sequence[str]) -> str:
    """Return for example "left, centre or right"."""
    return " or ".join(filter(None, (", ".join(sides[:-1]), sides[-1])))


def following(steps: Sequence[Step], index: int, path: str) -> int:
    """Return the step after this one for a wearer on this path; len(steps) = the end."""
    return next((i for i in range(index + 1, len(steps)) if steps[i].path in ("", path)), len(steps))


def next_stop(steps: Sequence[Step], index: int, path: str) -> tuple[int, list[str]]:
    """Return the next step that has a marker, and the messages of the steps passed on the way."""
    passed: list[str] = []
    index = following(steps, index, path)
    while index < len(steps) and not steps[index].markers:
        passed += [text for text in (steps[index].seen, steps[index].confirmed) if text]
        index = following(steps, index, steps[index].path)
    return index, passed


def is_way_back(steps: Sequence[Step], junction: int, side: str) -> bool:
    """True when this side leads back to a marker of the junction, so it is a wrong turn."""
    index = next_stop(steps, junction, side)[0]
    while index < len(steps) and steps[index].path == side:
        if set(steps[index].markers) & set(steps[junction].markers):
            return True
        index = next_stop(steps, index, side)[0]
    return False


class StepRoute:
    """Guides along the steps, with the same methods and events as Route and LoungeRoute."""

    def __init__(self, steps: Sequence[Step]) -> None:
        self.steps = list(steps)
        self.ids = {i for step in self.steps for i in step.markers}
        self._groups = {frozenset(step.markers) for step in self.steps}
        self.reset()

    def reset(self) -> None:
        """Start again at the first step with nothing awaiting confirmation."""
        self.index = 0
        self.centre_tap_at: float | None = None  # when the wearer tapped the phone once for the centre path
        self.pending: int | None = None
        self.confirmation: dict[str, Any] | None = None  # what to say after the last confirm()
        self.choice_ready = False

    def _is_here(self, seen: set[int], step: Step) -> bool:
        """True when only this step's markers are seen, or also the ones that hang beside them."""
        here = set(step.markers)
        return seen == here or (here < seen and frozenset(seen) in self._groups)

    def observe(self, ids: Iterable[int]) -> dict[str, Any]:
        """Observe only. A new observation cancels permission from the previous frame."""
        seen = {int(i) for i in ids}
        self.pending, self.choice_ready = None, False
        step = self.steps[self.index] if self.index < len(self.steps) else None
        junction = step is not None and is_junction(self.steps, self.index)
        event: dict[str, Any] = {
            "seen": sorted(seen), "expected": step.markers[0] if step and not junction else None, "text": None,
        }
        if step is None:
            status = "complete"
        elif not seen:
            status = "not_visible"
        elif self._is_here(seen, step):
            status = "choice_visible" if junction else "expected_visible"
            self.choice_ready, self.pending = junction, event["expected"]
            if junction:
                event["choices"] = choices(self.steps, self.index)
            event |= {"name": step.name, "text": step.seen, "duplicate_key": f"route:{self.index}"}
        elif seen < set(step.markers):
            status = "partial_junction"
        elif len(seen) > 1:
            status = "ambiguous"
        elif not seen <= self.ids:
            status = "unknown"
        else:
            status = "out_of_order"
        return {**event, "status": status}

    def _go_on(self, first: list[Optional[str]], path: str, default: str) -> str:
        """Move to the next step that has a marker; return everything to say now."""
        self.index, passed = next_stop(self.steps, self.index, path)
        self.pending, self.choice_ready, self.centre_tap_at = None, False, None
        return " ".join([text for text in first if text] + passed) or default

    def confirm(self, marker_id: int | None) -> bool:
        """Confirm a visible ordinary step, never a junction."""
        if self.pending is None or marker_id != self.pending:
            return False
        step, index = self.steps[self.index], self.index
        self.confirmation = {
            "status": "confirmed", "name": step.name, "seen": sorted(step.markers), "expected": None,
            "text": self._go_on([step.confirmed or "Confirmed."], step.path, ""),
            "duplicate_key": f"route:{index}:confirmed",
        }
        return True

    def choose(self, side: str) -> dict[str, Any] | None:
        """Take one side at a visible junction; return what to say, or None if this is not possible now."""
        if not self.choice_ready or side not in choices(self.steps, self.index):
            return None
        step, index = self.steps[self.index], self.index
        return {
            "status": "branch_selected", "name": side, "seen": sorted(step.markers), "expected": None,
            "stop": step.name, "wrong_turn": is_way_back(self.steps, index, side),
            "text": self._go_on([step.confirmed], side, f"{side.capitalize()} chosen."),
            "duplicate_key": f"route:{index}:{side}",
        }

    def progress(self) -> list[tuple[str, str]]:
        """Return (name, "done" / "current" / "todo") for every step with a marker, for the dashboard.

        The steps of one side are listed only while the wearer is on that side.
        """
        here = self.steps[self.index] if self.index < len(self.steps) else None
        shown = []
        for i, step in enumerate(self.steps):
            on_my_side = here is not None and here.path == step.path and self._junction_of(i) == self._junction_of(self.index)
            if step.markers and (not step.path or on_my_side):
                shown.append((step.name, "done" if i < self.index else "current" if i == self.index else "todo"))
        return shown

    def _junction_of(self, index: int) -> int:
        """Return the last step for everyone before (or at) this one."""
        return next(i for i in range(index, -1, -1) if not self.steps[i].path)
