"""Session results in SQLite, the Analysis view and the report (no camera, YOLO or audio)."""
import contextlib
import io
import os
import sqlite3
import tempfile
import time
import unittest

import numpy as np

import main
from scripts import report
from src import dashboard
from src.navigation.lounge import LoungeRoute
from src.session_store import NO_SESSION, SessionStore, analyse, compare, earlier_sessions
from src.voice_guidance import PrintBackend, VoiceGuidance


class StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.path = os.path.join(self.folder, "test.db")
        self.now = 0.0

    def start(self, route: str = "lounge", **kwargs) -> SessionStore:
        session = SessionStore(self.path, route=route, checkpoints_total=4 if route == "lounge" else 0,
                               clock=lambda: self.now, **kwargs)
        self.addCleanup(session.close)
        return session

    def read(self, function, *args):
        with contextlib.closing(sqlite3.connect(self.path)) as db:
            return function(db, *args)

    def walk(self, *steps, seconds: float = 10, **kwargs) -> int:
        """Walk the lounge route with the real key handling; return the session number."""
        session, route = self.start(**kwargs), LoungeRoute()
        with VoiceGuidance(PrintBackend, min_gap=0) as voice, contextlib.redirect_stdout(io.StringIO()):
            for key, markers in steps:
                self.now += seconds
                main._handle_key(ord(key), voice, route, route.observe(markers), "lounge", session)
        session.close()
        return session.id


RIGHT = (("c", [10]), ("r", [20, 30]), ("c", [50]), ("c", [60]))
LEFT = (("c", [10]), ("l", [20, 30]), ("c", [40]), ("c", [30]), ("c", [50]), ("c", [60]))


class RouteResultTests(StoreCase):
    def test_right_branch(self) -> None:
        a = self.read(analyse, self.walk(*RIGHT))
        self.assertEqual((a.completed, a.done, a.total, a.wrong_turns), (True, 4, 4, 0))
        self.assertEqual(a.route_time_s, 30)  # waiting before the first checkpoint does not count
        self.assertEqual(a.legs, (("First junction", 10), ("Second junction", 10), ("Destination", 10)))

    def test_dead_end_is_a_wrong_turn_but_can_be_completed(self) -> None:
        a = self.read(analyse, self.walk(*LEFT))
        self.assertEqual((a.completed, a.wrong_turns, a.route_time_s), (True, 1, 50))

    def test_reset_starts_a_new_attempt(self) -> None:
        a = self.read(analyse, self.walk(*RIGHT[:2], ("x", []), *RIGHT[:1]))
        self.assertEqual((a.completed, a.done, a.route_time_s), (False, 1, None))
        a = self.read(analyse, self.walk(*RIGHT, ("x", []), *RIGHT[:2]))
        self.assertEqual((a.completed, a.done), (True, 4))  # the finished attempt still counts

    def test_history_has_only_earlier_real_tries_on_the_same_route(self) -> None:
        self.walk(*RIGHT, seconds=10)
        self.walk(*LEFT, seconds=20)
        self.walk(*RIGHT, source="video")
        self.walk()  # started and stopped, nothing tried
        self.start(route="basic").close()
        last = self.walk(*RIGHT[:1])
        history = compare(self.read(earlier_sessions, "lounge", last))
        self.assertEqual((history.sessions, history.completed, history.wrong_turn_sessions), (2, 2, 1))
        self.assertEqual(history.route_time_s, (30 + 100) / 2)


class ResultTests(StoreCase):
    def test_speed_ignores_a_camera_loss(self) -> None:
        session = self.start(route="none")
        for i in range(41):
            if i == 20:
                session.event("camera_lost")
                self.now += 60
            self.now += 0.1
            session.frame(25)
        session.close()
        a = self.read(analyse, session.id)
        self.assertAlmostEqual(a.fps, 10)
        self.assertEqual((a.detection_ms, a.camera_lost, a.completed), (25, 1, None))

    def test_speech_is_saved_without_the_repeats(self) -> None:
        session = self.start(route="none")
        with VoiceGuidance(PrintBackend, min_gap=0, on_result=session.speech) as voice, \
                contextlib.redirect_stdout(io.StringIO()):
            for _ in range(5):
                voice.speak({"label": "chair", "confidence": 0.9, "zone": "left"})
                self.assertTrue(voice.manager.wait_until_idle(2))
            voice.mute()
        session.close()
        a = self.read(analyse, session.id)
        self.assertEqual((a.spoken, a.failed, a.announced), (1, 0, (("chair", 1),)))
        self.assertGreaterEqual(a.delay_s, 0)

    def test_too_far_and_mute_are_events(self) -> None:
        session, route = self.start(), LoungeRoute()
        with VoiceGuidance(PrintBackend, min_gap=0) as voice, contextlib.redirect_stdout(io.StringIO()):
            main._handle_key(ord("c"), voice, route, {**route.observe([10]), "too_far": True}, "lounge", session)
            main._handle_key(ord("m"), voice, route, None, "lounge", session)
        session.close()
        events = self.read(lambda db: [e for (e,) in db.execute("SELECT event FROM events")])
        self.assertEqual(events, ["too_far", "muted"])

    def test_results_are_on_disk_while_running(self) -> None:
        session = self.start()
        session.event("route_reset")
        end = time.monotonic() + 3
        while not (rows := self.read(lambda db: db.execute("SELECT * FROM events").fetchall())) and time.monotonic() < end:
            time.sleep(0.01)
        self.assertEqual(len(rows), 1)


class FailureTests(StoreCase):
    def test_program_goes_on_without_a_database(self) -> None:
        with contextlib.redirect_stdout(io.StringIO()):
            session = SessionStore(os.path.join(self.folder, "missing", "test.db"))
        self.assertTrue(session.failed)
        session.frame(10)
        session.event("muted")
        session.toggle_analysis()
        self.assertTrue(session.analysis_open)
        self.assertIsNone(session.analysis())
        session.close()

    def test_a_write_error_is_reported_once_and_does_not_stop_the_thread(self) -> None:
        session = self.start()
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            session._write("INSERT INTO nowhere VALUES (1)")
            for _ in range(20):
                session.event("muted")
            session.close()
        self.assertTrue(session.failed)
        self.assertEqual(printed.getvalue().count("not working"), 1)

    def test_nothing_opens_without_a_session(self) -> None:
        NO_SESSION.toggle_analysis()
        self.assertFalse(NO_SESSION.analysis_open)


class ViewTests(StoreCase):
    def wait_for_results(self, session: SessionStore):
        end = time.monotonic() + 3
        while (result := session.analysis()) is None and time.monotonic() < end:
            time.sleep(0.01)
        return result

    def test_a_opens_and_closes_the_view(self) -> None:
        self.walk(*RIGHT)
        self.now = 1000.0
        session = self.start()
        main._handle_key(ord("a"), None, None, None, "lounge", session)
        self.assertTrue(session.analysis_open)
        now, before = self.wait_for_results(session)
        self.assertEqual((now.done, now.total, before.sessions), (0, 4, 1))
        main._handle_key(ord("a"), None, None, None, "lounge", session)
        self.assertFalse(session.analysis_open)

    def test_view_fits_every_picture_size(self) -> None:
        last = self.walk(*LEFT)
        data = self.read(lambda db: (analyse(db, last), compare([analyse(db, last)])))
        for height, width in ((1080, 1920), (1920, 1080), (480, 640)):
            for analysis in (data, ()):
                frame = np.zeros((height, width, 3), dtype=np.uint8)
                closed, opened = dashboard.draw(frame, []), dashboard.draw(frame, [], analysis=analysis)
                changed = np.argwhere((closed != opened).any(axis=2))
                s = min(1.4, max(height, dashboard.MIN_PICTURE_HEIGHT) / 1080)
                self.assertGreater(changed[:, 1].min(), 460 * s)  # not over the panel
                self.assertLess(changed[:, 0].max(), closed.shape[0] - 144 * s)  # not over the message bar

    def test_warning_when_not_saved(self) -> None:
        frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
        self.assertFalse((dashboard.draw(frame, []) == dashboard.ERROR).all(axis=2).any())
        self.assertTrue((dashboard.draw(frame, [], not_saved=True) == dashboard.ERROR).all(axis=2).any())


class ReportTests(StoreCase):
    def run_report(self, *args: str) -> str:
        with contextlib.redirect_stdout(io.StringIO()) as out:
            report.main(["--db", self.path, *args])
        return out.getvalue()

    def test_list_details_and_export(self) -> None:
        first = self.walk(*LEFT, tester="P1")
        self.walk(*RIGHT, source="video")
        listed = self.run_report()
        self.assertIn("lounge: 1 sessions, 1 completed, 50 s route time", listed)
        self.assertIn("lounge: 2 sessions", self.run_report("--all"))
        self.assertIn("Back at first junction", self.run_report("--session", str(first)))
        folder = os.path.join(self.folder, "out")
        self.run_report("--export", folder, "--tester", "P1")
        with open(os.path.join(folder, "checkpoints.csv"), encoding="utf-8-sig") as file:
            self.assertEqual(len(file.readlines()), 1 + len(LEFT))

    def test_plain_message_without_results(self) -> None:
        for args in (["--db", self.path], ["--db", self.path, "--session", "99"]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as stopped:
                report.main(args)
            self.assertRegex(str(stopped.exception), "No results yet|There is no session")
            self.start().close()


if __name__ == "__main__":
    unittest.main()
