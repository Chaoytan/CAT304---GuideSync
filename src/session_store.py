"""Session results in SQLite, for the operator's Analysis view and `python -m scripts.report`.

One row in `sessions` for each run of main.py, with its checkpoints, speech results and
events. No pictures, video or names are stored.

Only a background thread writes to the file, so a slow disk never delays the camera or
the speech. If the database fails, the program goes on without it and `failed` is True.

Times called `at_s` are seconds since the session started.
"""
from __future__ import annotations

import csv
import json
import os
import queue
import sqlite3
import statistics
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    started_at TEXT NOT NULL,          -- local date and time
    duration_s REAL NOT NULL DEFAULT 0,
    route TEXT NOT NULL,               -- none / basic / lounge, or the name of a saved route
    source TEXT NOT NULL,              -- live / video / fake
    tester TEXT NOT NULL DEFAULT '',   -- a code such as P1, never a name
    checkpoints_total INTEGER NOT NULL DEFAULT 0,
    attempt INTEGER NOT NULL DEFAULT 1, -- goes up when the route is reset
    frames INTEGER NOT NULL DEFAULT 0,
    fps REAL,                          -- average, without camera losses
    detection_ms REAL,                 -- average time for markers and detection
    settings TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS checkpoints (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    attempt INTEGER NOT NULL,
    at_s REAL NOT NULL,
    name TEXT NOT NULL,
    leg_s REAL,                        -- time since the checkpoint before; empty for the first
    choice TEXT NOT NULL DEFAULT '',   -- left / centre / right at a junction
    wrong_turn INTEGER NOT NULL DEFAULT 0,
    done INTEGER NOT NULL,             -- checkpoints done after this one
    total INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS speech (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    at_s REAL NOT NULL,
    result TEXT NOT NULL,              -- spoken / interrupted / engine_error / dropped
    reason TEXT NOT NULL,
    kind TEXT NOT NULL,                -- object / route / system / user / text
    subject TEXT NOT NULL,             -- e.g. obj:chair
    text TEXT NOT NULL,
    delay_s REAL                       -- from the message being made to the voice starting
);
CREATE TABLE IF NOT EXISTS events (
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    at_s REAL NOT NULL,
    event TEXT NOT NULL                -- camera_lost / camera_restored / muted / unmuted / route_reset / too_far / centre_width 0.8
);
CREATE INDEX IF NOT EXISTS checkpoints_session ON checkpoints(session_id);
CREATE INDEX IF NOT EXISTS speech_session ON speech(session_id);
CREATE INDEX IF NOT EXISTS events_session ON events(session_id);
"""
HISTORY_SIZE = 10
MIN_DURATION_S = 10  # a shorter run without a route is only a start-up check
_SAVE_EVERY_S = 2.0
_REFRESH_S = 1.0


@dataclass(frozen=True)
class Analysis:
    """The results of one session."""

    id: int
    started_at: str
    route: str
    source: str
    tester: str
    duration_s: float
    completed: Optional[bool]  # None without a route
    route_time_s: Optional[float]  # from the first to the last confirmed checkpoint
    done: int
    total: int
    wrong_turns: int
    too_far: int
    camera_lost: int
    fps: Optional[float]
    detection_ms: Optional[float]
    delay_s: Optional[float]  # median speech delay
    spoken: int
    interrupted: int
    failed: int
    legs: tuple[tuple[str, float], ...]  # (checkpoint, seconds since the one before)
    announced: tuple[tuple[str, int], ...]  # (object, times spoken)


@dataclass(frozen=True)
class History:
    """Averages over earlier sessions on the same route. None = no data."""

    sessions: int
    completed: int
    wrong_turn_sessions: int
    camera_lost_sessions: int
    route_time_s: Optional[float]  # completed sessions only
    duration_s: Optional[float]
    delay_s: Optional[float]
    fps: Optional[float]
    detection_ms: Optional[float]


def analyse(db: sqlite3.Connection, session_id: int) -> Analysis:
    """Work out the results of one session.

    After a route reset, the newest completed attempt counts, or else the newest attempt.
    """
    row = db.execute("SELECT started_at, route, source, tester, duration_s, checkpoints_total, attempt, fps, detection_ms"
                     " FROM sessions WHERE id = ?", (session_id,)).fetchone()
    if row is None:
        raise LookupError(f"No session {session_id}")
    started_at, route, source, tester, duration, total, attempt, fps, detection_ms = row
    finished = db.execute("SELECT MAX(attempt) FROM checkpoints WHERE session_id = ? AND done = total",
                          (session_id,)).fetchone()[0]
    stops = db.execute("SELECT name, leg_s, done, total FROM checkpoints"
                       " WHERE session_id = ? AND attempt = ? ORDER BY rowid", (session_id, finished or attempt)).fetchall()
    results = dict(db.execute("SELECT result, COUNT(*) FROM speech WHERE session_id = ? GROUP BY result", (session_id,)))
    events = dict(db.execute("SELECT event, COUNT(*) FROM events WHERE session_id = ? GROUP BY event", (session_id,)))
    delays = [d for (d,) in db.execute("SELECT delay_s FROM speech WHERE session_id = ? AND result = 'spoken'"
                                       " AND delay_s IS NOT NULL", (session_id,))]
    announced = db.execute("SELECT substr(subject, 5), COUNT(*) FROM speech WHERE session_id = ? AND result = 'spoken'"
                           " AND subject LIKE 'obj:%' GROUP BY subject ORDER BY 2 DESC, 1", (session_id,)).fetchall()
    legs = tuple((name, leg) for name, leg, _, _ in stops if leg is not None)
    return Analysis(
        id=session_id, started_at=started_at, route=route, source=source, tester=tester, duration_s=duration,
        completed=None if route == "none" else finished is not None,
        route_time_s=sum(leg for _, leg in legs) if legs else None,
        done=stops[-1][2] if stops else 0,
        total=stops[-1][3] if stops else total,
        wrong_turns=db.execute("SELECT COALESCE(SUM(wrong_turn), 0) FROM checkpoints WHERE session_id = ?",
                               (session_id,)).fetchone()[0],
        too_far=events.get("too_far", 0), camera_lost=events.get("camera_lost", 0),
        fps=fps, detection_ms=detection_ms, delay_s=statistics.median(delays) if delays else None,
        spoken=results.get("spoken", 0), interrupted=results.get("interrupted", 0), failed=results.get("engine_error", 0),
        legs=legs, announced=tuple(announced),
    )


def earlier_sessions(db: sqlite3.Connection, route: str, before_id: int, limit: int = HISTORY_SIZE) -> list[Analysis]:
    """Return the newest real sessions on this route before one session.

    Video and fake runs are left out, and so are runs in which nothing was tried.
    """
    tried = ("duration_s >= ?" if route == "none" else
             "duration_s >= ? AND EXISTS (SELECT 1 FROM checkpoints WHERE session_id = sessions.id)")
    ids = db.execute(f"SELECT id FROM sessions WHERE source = 'live' AND route = ? AND id < ? AND {tried}"
                     " ORDER BY id DESC LIMIT ?", (route, before_id, MIN_DURATION_S if route == "none" else 0, limit))
    return [analyse(db, i) for (i,) in ids.fetchall()]


def compare(sessions: list[Analysis]) -> History:
    """Average a list of sessions."""
    def mean(values: list[Optional[float]]) -> Optional[float]:
        known = [v for v in values if v is not None]
        return statistics.fmean(known) if known else None

    return History(
        sessions=len(sessions),
        completed=sum(bool(a.completed) for a in sessions),
        wrong_turn_sessions=sum(a.wrong_turns > 0 for a in sessions),
        camera_lost_sessions=sum(a.camera_lost > 0 for a in sessions),
        route_time_s=mean([a.route_time_s for a in sessions if a.completed]),
        duration_s=mean([a.duration_s for a in sessions]),
        delay_s=mean([a.delay_s for a in sessions]),
        fps=mean([a.fps for a in sessions]),
        detection_ms=mean([a.detection_ms for a in sessions]),
    )


def open_results(path: str) -> sqlite3.Connection:
    """Open the results read-only, so that looking at them can never change them."""
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def find_sessions(db: sqlite3.Connection, everything: bool, tester: str | None) -> list[Analysis]:
    """Return the chosen sessions, newest first."""
    ids = db.execute("SELECT id FROM sessions WHERE (? OR source = 'live') AND (? IS NULL OR tester = ?) ORDER BY id DESC",
                     (everything, tester, tester)).fetchall()
    return [analyse(db, i) for (i,) in ids]


def export_csv(db: sqlite3.Connection, sessions: list[Analysis], folder: str) -> list[str]:
    """Write one CSV with the results of each session, and one for each table; return the paths."""
    os.makedirs(folder, exist_ok=True)
    paths = []

    def write(name: str, columns: list[str], rows) -> None:
        path = os.path.join(folder, f"{name}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as file:  # -sig, so that Excel reads it correctly
            out = csv.writer(file)
            out.writerow(columns)
            out.writerows(rows)
        paths.append(path)

    columns = [name for name in Analysis.__dataclass_fields__ if name not in ("legs", "announced")]
    write("sessions", columns, [[getattr(a, name) for name in columns] for a in sessions])
    chosen = {a.id for a in sessions}
    for table in ("checkpoints", "speech", "events"):
        cursor = db.execute(f"SELECT * FROM {table} ORDER BY rowid")
        write(table, [c[0] for c in cursor.description], [row for row in cursor if row[0] in chosen])
    return paths


class SessionStore:
    """Saves one session. Without a path every method does nothing."""

    def __init__(self, path: Optional[str], route: str = "none", source: str = "live", tester: str = "",
                 checkpoints_total: int = 0, settings: Optional[dict[str, Any]] = None,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.failed = False
        self.analysis_open = False
        self._analysis: Optional[tuple[Analysis, History]] = None
        self._asked_at = 0.0
        self._clock = clock
        self._start = self._saved_at = clock()
        self._attempt = 1
        self._last_checkpoint: Optional[float] = None
        self._frames = self._gaps = 0
        self._gap_s = self._work_ms = 0.0
        self._last_frame: Optional[float] = None
        self._jobs: queue.SimpleQueue = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self.id = 0
        if path is None:
            return
        try:
            self._db = sqlite3.connect(path, check_same_thread=False)  # after this only the thread uses it
            self._db.executescript(SCHEMA)
            with self._db:
                self.id = self._db.execute(
                    "INSERT INTO sessions (started_at, route, source, tester, checkpoints_total, settings)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (f"{datetime.now():%Y-%m-%d %H:%M:%S}", route, source, tester, checkpoints_total,
                     json.dumps(settings or {}, default=str))).lastrowid
        except sqlite3.Error as exc:
            self._fail(exc)
            return
        self._thread = threading.Thread(target=self._run, name="session-store", daemon=True)
        self._thread.start()

    # --- what happened (called by the main loop, and by the speech thread) ---
    def frame(self, work_ms: float) -> None:
        """Count one handled frame, and save the averages now and then."""
        now = self._clock()
        if self._last_frame is not None:
            self._gaps += 1
            self._gap_s += now - self._last_frame
        self._last_frame = now
        self._frames += 1
        self._work_ms += work_ms
        if now - self._saved_at >= _SAVE_EVERY_S:
            self._save_totals()

    def checkpoint(self, name: str, progress: list[tuple[str, str]], choice: str = "", wrong_turn: bool = False) -> None:
        """Save a confirmed checkpoint or a branch choice, with the route progress after it."""
        now = self._clock()
        leg = None if self._last_checkpoint is None else now - self._last_checkpoint
        self._last_checkpoint = now
        done = sum(state == "done" for _, state in progress)
        self._write("INSERT INTO checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    self.id, self._attempt, now - self._start, name, leg, choice, int(wrong_turn), done, len(progress))

    def event(self, name: str) -> None:
        """Save something that happened, e.g. "camera_lost"."""
        now = self._clock()
        if name == "camera_lost":
            self._last_frame = None  # the pause must not lower the average speed
        elif name == "route_reset":
            self._attempt += 1
            self._last_checkpoint = None
        self._write("INSERT INTO events VALUES (?, ?, ?)", self.id, now - self._start, name)

    def speech(self, entry: dict[str, Any]) -> None:
        """Save one speech result from ``SpeechManager``."""
        if "text" in entry:  # pause and resume have no text; they are saved as events
            self._write("INSERT INTO speech VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        self.id, self._clock() - self._start, entry["event"], entry["reason"], entry["kind"],
                        entry["key"], entry["text"], entry.get("latency_s"))

    # --- Analysis view ---
    def toggle_analysis(self) -> None:
        """Open or close the Analysis view."""
        if self._thread is None and not self.failed:
            return  # nothing is being saved
        self.analysis_open = not self.analysis_open
        self._analysis, self._asked_at = None, 0.0

    def analysis(self) -> Optional[tuple[Analysis, History]]:
        """Return the newest results for the view, and ask for fresh ones every second. Never waits."""
        now = self._clock()
        if self._thread is not None and (not self._asked_at or now - self._asked_at >= _REFRESH_S):
            self._asked_at = now
            self._save_totals()
            self._jobs.put(self._analyse)
        return self._analysis

    def _analyse(self) -> None:
        current = analyse(self._db, self.id)
        self._analysis = current, compare(earlier_sessions(self._db, current.route, self.id))

    # --- writing ---
    def _save_totals(self) -> None:
        now = self._saved_at = self._clock()
        self._write("UPDATE sessions SET duration_s = ?, attempt = ?, frames = ?, fps = ?, detection_ms = ? WHERE id = ?",
                    now - self._start, self._attempt, self._frames,
                    self._gaps / self._gap_s if self._gap_s else None,
                    self._work_ms / self._frames if self._frames else None, self.id)

    def _write(self, sql: str, *values: Any) -> None:
        if self._thread is not None and not self.failed:
            self._jobs.put((sql, values))

    def _fail(self, exc: Exception) -> None:
        self.failed = True
        print(f"Session database not working, this session is not fully saved: {exc}")

    def _run(self) -> None:
        """Do the waiting jobs in order; everything that is waiting is saved together."""
        while True:
            job = self._jobs.get()
            try:
                with self._db:
                    while job is not None:
                        if not self.failed:
                            job() if callable(job) else self._db.execute(*job)
                        if self._jobs.empty():
                            break
                        job = self._jobs.get()
            except sqlite3.Error as exc:
                self._fail(exc)
            if job is None:
                self._db.close()
                return

    def close(self) -> None:
        """Save the last results and close the file."""
        if self._thread is not None:
            self._save_totals()
            self._jobs.put(None)
            self._thread.join(timeout=5.0)
            self._thread = None


NO_SESSION = SessionStore(None)  # for callers that do not save anything
