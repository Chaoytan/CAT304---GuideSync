"""Show and export the saved session results. No camera, model or window needed.

Run from the project folder:
    python -m scripts.report                    # real sessions, newest first, and the averages
    python -m scripts.report --all              # also video files and the fake demo
    python -m scripts.report --tester P1        # only one tester
    python -m scripts.report --session 12       # everything about one session
    python -m scripts.report --export reports   # CSV files for Excel

The results are read from logs/guidesync.db, which main.py fills. It is never changed here.
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import sys
from pathlib import Path

from src import config
from src.dashboard import analysis_rows
from src.session_store import Analysis, analyse, compare, earlier_sessions

TABLES = ("checkpoints", "speech", "events")


def open_database(path: str) -> sqlite3.Connection:
    """Open the results read-only, so that this script can never change them."""
    return sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)


def find_sessions(db: sqlite3.Connection, everything: bool, tester: str | None) -> list[Analysis]:
    """Return the chosen sessions, newest first."""
    ids = db.execute("SELECT id FROM sessions WHERE (? OR source = 'live') AND (? IS NULL OR tester = ?) ORDER BY id DESC",
                     (everything, tester, tester)).fetchall()
    return [analyse(db, i) for (i,) in ids]


def print_list(sessions: list[Analysis]) -> None:
    """Print one line for each session, then the averages of each route."""
    def number(value: float | None, digits: int = 0) -> str:
        return "-" if value is None else f"{value:.{digits}f}"

    print(f"{'ID':>4}  {'Started':19}  {'Route':7} {'Source':6} {'Tester':8} {'Done':>5} {'Route s':>8} {'Wrong':>5} {'Delay s':>7} {'FPS':>4}")
    for a in sessions:
        done = "-" if a.completed is None else f"{a.done}/{a.total}"
        print(f"{a.id:>4}  {a.started_at:19}  {a.route:7} {a.source:6} {a.tester[:8]:8} {done:>5} "
              f"{number(a.route_time_s):>8} {a.wrong_turns:>5} {number(a.delay_s, 1):>7} {number(a.fps):>4}")
    print("\nAverages:")
    for route in sorted({a.route for a in sessions}):
        chosen = [a for a in sessions if a.route == route]
        h = compare(chosen)
        finished = "" if route == "none" else f"{h.completed} completed, {number(h.route_time_s)} s route time, "
        print(f"  {route}: {h.sessions} sessions, {finished}{number(h.delay_s, 1)} s speech delay, {number(h.fps)} FPS")


def print_session(db: sqlite3.Connection, session_id: int) -> None:
    """Print the same results as the Analysis view."""
    a = analyse(db, session_id)
    before = compare(earlier_sessions(db, a.route, a.id))
    print(f"Session {a.id}, {a.started_at}, route {a.route}, source {a.source}, tester {a.tester or '-'}\n")
    print(f"{'':18}{'This session':34}Last {before.sessions} earlier sessions, same route")
    for label, mine, others in analysis_rows(a, before):
        print(f"{label:18}{mine:34}{others}")
    if a.legs:
        print("\nTime to reach each checkpoint, from the one before:")
        for name, seconds in a.legs:
            print(f"  {name:26}{seconds:6.1f} s")
    if a.announced:
        print("\nTimes spoken: " + ", ".join(f"{name} {count}" for name, count in a.announced))


def export(db: sqlite3.Connection, sessions: list[Analysis], folder: str) -> None:
    """Write one CSV with the results of each session, and one for each table."""
    os.makedirs(folder, exist_ok=True)

    def write(name: str, columns: list[str], rows) -> None:
        path = os.path.join(folder, f"{name}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as file:  # -sig, so that Excel reads it correctly
            out = csv.writer(file)
            out.writerow(columns)
            out.writerows(rows)
        print(f"Saved {path}")

    columns = [name for name in Analysis.__dataclass_fields__ if name not in ("legs", "announced")]
    write("sessions", columns, [[getattr(a, name) for name in columns] for a in sessions])
    chosen = {a.id for a in sessions}
    for table in TABLES:
        cursor = db.execute(f"SELECT * FROM {table} ORDER BY rowid")
        write(table, [c[0] for c in cursor.description], [row for row in cursor if row[0] in chosen])


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Show and export GuideSync session results")
    p.add_argument("--db", default=os.path.join(config.LOG_DIR, config.SESSION_DB_NAME), help="database file (default: %(default)s)")
    p.add_argument("--all", action="store_true", help="also show video files and the fake demo")
    p.add_argument("--tester", help="only sessions of this tester code")
    p.add_argument("--session", type=int, metavar="ID", help="show everything about one session")
    p.add_argument("--export", metavar="FOLDER", help="write CSV files to this folder")
    args = p.parse_args(argv)
    if not os.path.isfile(args.db):
        sys.exit(f"No results yet: {args.db} does not exist. Run main.py first.")
    db = open_database(args.db)
    try:
        if args.session is not None:
            try:
                print_session(db, args.session)
            except LookupError:
                sys.exit(f"There is no session {args.session}.")
            return
        sessions = find_sessions(db, args.all, args.tester)
        if not sessions:
            sys.exit("No matching sessions. Video files and the fake demo are shown only with --all.")
        if args.export:
            export(db, sessions, args.export)
        else:
            print_list(sessions)
    except sqlite3.Error as exc:
        sys.exit(f"Could not read {args.db}: {exc}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
