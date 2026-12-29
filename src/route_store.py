"""The routes that can be changed in the app, in the same SQLite file as the results.

A route is a list of steps; navigation/step_route.py explains them. "basic" and "lounge" are
built in: they use their own files in navigation/ until a changed copy is saved here, and
deleting the copy brings the original back.
"""
from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from typing import Any, Optional, Sequence

from src import config
from src.navigation.direction_checkpoint import Route
from src.navigation.lounge import LoungeRoute
from src.navigation.step_route import SIDES, Step, StepRoute, choices, is_junction, next_stop

BUILT_IN = ("none", "basic", "lounge")
DICTIONARY = "DICT_4X4_100"  # its first 50 markers are the same as DICT_4X4_50, so all our printed markers fit
MAX_MARKER_ID = 99
MAX_MARKERS = 3  # at one step: a junction can have one marker for each side
NAME_LENGTH = 30

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routes (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE   -- "basic" or "lounge" = a changed copy of the built-in route
);
CREATE TABLE IF NOT EXISTS route_steps (
    route_id INTEGER NOT NULL REFERENCES routes(id) ON DELETE CASCADE,
    position INTEGER NOT NULL,         -- 0 = the start
    name TEXT NOT NULL,                -- for the operator and the results
    path TEXT CHECK (path IN ('left', 'centre', 'right')),  -- NULL = for everyone
    marker_ids TEXT,                   -- printed ArUco numbers, e.g. 20 + 30; NULL = no marker
    seen TEXT,                         -- said when the markers are seen; NULL = nothing
    confirmed TEXT,                    -- said after confirming or choosing; NULL = nothing
    PRIMARY KEY (route_id, position)
);
"""


class RouteError(ValueError):
    """A choice that cannot be saved; the text is for the operator."""


class RouteStore:
    """Reads and changes the saved routes. Each call opens the file only for a moment."""

    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or os.path.join(config.LOG_DIR, config.SESSION_DB_NAME)

    def _open(self) -> closing[sqlite3.Connection]:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        db = sqlite3.connect(self.path)
        try:
            db.execute("PRAGMA foreign_keys = ON")
            db.executescript(_SCHEMA)
            _allow_centre(db)
        except sqlite3.Error:
            db.close()
            raise
        return closing(db)

    def _read(self, sql: str, *values: Any) -> list[tuple]:
        """Return the rows, or nothing when there is no file yet."""
        if not os.path.isfile(self.path):
            return []
        with self._open() as db:
            return db.execute(sql, values).fetchall()

    # --- reading ---
    def routes(self) -> list[str]:
        """Return the names of the team's own routes."""
        names = [name for (name,) in self._read("SELECT name FROM routes ORDER BY name COLLATE NOCASE")]
        return [name for name in names if name not in BUILT_IN]

    def changed(self, route: str) -> bool:
        """True when a route is saved here; a built-in one is then a changed copy."""
        return bool(self._read("SELECT 1 FROM routes WHERE name = ?", route))

    def steps(self, route: str) -> list[Step]:
        """Return the steps of a route: the saved ones, or else those of the built-in route."""
        rows = self._read("SELECT s.name, path, marker_ids, seen, confirmed FROM route_steps s"
                          " JOIN routes ON route_id = routes.id WHERE routes.name = ? ORDER BY position", route)
        if not rows:
            return {"basic": _basic_steps, "lounge": _lounge_steps}.get(route, list)()
        return [Step(name, path or "", tuple(map(int, ids.split(" + "))) if ids else (), seen, confirmed)
                for name, path, ids, seen, confirmed in rows]

    def mode(self, route: str) -> str:
        """Return which keys and phone buttons a route needs: those of "none", "basic" or, with a junction, "lounge"."""
        if route in BUILT_IN and not self.changed(route):
            return route
        steps = self.steps(route)
        return "lounge" if any(is_junction(steps, i) for i in range(len(steps))) else "basic"

    def sides(self, route: str) -> tuple[str, ...]:
        """Return every side that can be chosen somewhere on a route, from left to right."""
        used = {step.path for step in self.steps(route)}
        return tuple(side for side in SIDES if side in used)

    def guidance(self, route: str) -> Route | LoungeRoute | StepRoute:
        """Return a route to walk; an unchanged built-in one is the original."""
        if route in BUILT_IN and not self.changed(route):
            return LoungeRoute() if route == "lounge" else Route()
        return StepRoute(self.steps(route))

    # --- changing ---
    def save(self, name: str, steps: Sequence[Step], old_name: str = "") -> str:
        """Save a new route, or change the one called `old_name`; return the name as saved."""
        name = _tidy(name) or ""
        if not name:
            raise RouteError("Type a name for the route.")
        if name.lower() in BUILT_IN and name != old_name:
            raise RouteError(f'"{name}" is the name of a built-in choice. Use another name.')
        steps = [Step(_tidy(s.name) or "", s.path, tuple(s.markers), _tidy(s.seen), _tidy(s.confirmed)) for s in steps]
        check(steps)
        with self._open() as db:
            try:
                with db:  # all of it or nothing
                    row = db.execute("SELECT id FROM routes WHERE name = ?", (old_name,)).fetchone() if old_name else None
                    if row:
                        route_id = row[0]
                        db.execute("UPDATE routes SET name = ? WHERE id = ?", (name, route_id))
                    else:
                        route_id = db.execute("INSERT INTO routes (name) VALUES (?)", (name,)).lastrowid
                    db.execute("DELETE FROM route_steps WHERE route_id = ?", (route_id,))
                    db.executemany("INSERT INTO route_steps VALUES (?, ?, ?, ?, ?, ?, ?)", [
                        (route_id, i, s.name, s.path or None, " + ".join(map(str, s.markers)) or None, s.seen, s.confirmed)
                        for i, s in enumerate(steps)])
            except sqlite3.IntegrityError as exc:
                raise RouteError(f'There is already a route called "{name}".') from exc
        return name

    def delete(self, name: str) -> None:
        """Delete a route, or bring back the original of a built-in one. The results of earlier walks stay."""
        with self._open() as db, db:
            db.execute("DELETE FROM routes WHERE name = ?", (name,))


def _allow_centre(db: sqlite3.Connection) -> None:
    """Rebuild the table of a file from before the centre path; SQLite cannot change its CHECK."""
    def is_old() -> bool:
        return "'centre'" not in db.execute("SELECT sql FROM sqlite_master WHERE name = 'route_steps'").fetchone()[0]

    if not is_old():
        return
    with db:  # all of it or nothing
        db.execute("BEGIN IMMEDIATE")
        if is_old():  # another window may have done it just now
            db.execute("ALTER TABLE route_steps RENAME TO old_route_steps")
            db.execute(_SCHEMA[_SCHEMA.index("CREATE TABLE IF NOT EXISTS route_steps"):])
            db.execute("INSERT INTO route_steps SELECT * FROM old_route_steps")
            db.execute("DROP TABLE old_route_steps")


def check(steps: Sequence[Step]) -> None:
    """Refuse a route on which the wearer could get stuck or miss something."""
    if sum(bool(s.markers) for s in steps) < 2:
        raise RouteError("A route needs at least 2 steps with a marker: a start and a destination.")
    if steps[0].path or not steps[0].markers:
        raise RouteError("The first step must be a Main step and have a marker.")
    for i, step in enumerate(steps):
        where = f'Step {i + 1}, "{step.name}",'
        if not step.name:
            raise RouteError(f"Step {i + 1} has no name.")
        if len(step.markers) > MAX_MARKERS:
            raise RouteError(f"{where} has too many markers. The most is {MAX_MARKERS}.")
        if len(set(step.markers)) != len(step.markers):
            raise RouteError(f"{where} has the same marker twice.")
        if not all(0 <= m <= MAX_MARKER_ID for m in step.markers):
            raise RouteError(f'Step {i + 1}, "{step.name}": the marker ID must be from 0 to {MAX_MARKER_ID}.')
        if not any(any(c.isalnum() for c in text or "") for text in (step.seen, step.confirmed)):
            raise RouteError(f"{where} has no message, so the wearer would hear nothing.")
        junction = is_junction(steps, i)
        if junction:
            if len(choices(steps, i)) < 2:
                raise RouteError(f"{where} is a junction, so it needs steps for at least 2 of Left, Centre and Right after it.")
            if not step.markers or not step.seen:
                raise RouteError(f"{where} is a junction, so it needs a marker and a message when seen that asks for a choice.")
        for path in (choices(steps, i) if junction else (step.path,)) if step.markers else ():
            after = next_stop(steps, i, path)[0]
            if after < len(steps) and set(step.markers) & set(steps[after].markers):
                raise RouteError(f'{where} and the next one, "{steps[after].name}", use the same marker. '
                                 "The next one would be confirmed at the same place.")


def _basic_steps() -> list[Step]:
    return [Step(s["name"], "", (s["id"],), s["cue"], s["confirmed"]) for s in Route().steps]


def _lounge_steps() -> list[Step]:
    """Write the lounge route as steps. The way back uses the second marker of the junction."""
    route = LoungeRoute()

    def stop(state: str, path: str = "") -> Step:
        return Step(route.names[state], path, (route.stops[state][0],), route.cues[state], route.cues[f"{state}_confirmed"])

    return [
        stop("entrance"),
        Step(route.names["choice"], "", (20, 30), route.cues["choice"], None),
        Step("Left chosen", "left", (), None, route.cues["left"]),
        stop("dead_end", "left"),
        stop("return", "left"),
        Step("Right chosen", "right", (), None, route.cues["right"]),
        stop("turn"),
        stop("destination"),
    ]


def _tidy(text: Optional[str]) -> Optional[str]:
    return " ".join((text or "").split()) or None
