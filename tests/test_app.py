"""The Qt operator window, without showing it (no camera, YOLO or audio)."""
import os
import tempfile
import time
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest import mock

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QValidator
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox, QPushButton

    from src.app.guidance import GuidanceRun, Options
    from src.app.main_window import MainWindow
except ImportError:
    raise unittest.SkipTest("PySide6 is not installed")

import main
from src import config
from src.navigation.lounge import LoungeRoute
from src.navigation.step_route import Step
from src.route_store import RouteStore
from src.session_store import SessionStore, open_results
from src.voice_guidance import PrintBackend, VoiceGuidance
from src.zones import zone_for_object, zone_lines

YES, NO = QMessageBox.StandardButton.Yes, QMessageBox.StandardButton.No


def small_run(args, screen) -> int:
    """Stands in for main.run(): the real route, voice, results and keys, with one marker always in view."""
    route = LoungeRoute()
    session = SessionStore(os.path.join(config.LOG_DIR, config.SESSION_DB_NAME), route=args.route, tester=args.tester,
                           checkpoints_total=4)
    frame = SimpleNamespace(image=np.zeros((720, 1280, 3), np.uint8))
    with mock.patch("builtins.print"), VoiceGuidance(PrintBackend, min_gap=0, on_result=session.speech) as voice:
        screen.open()
        keep_running = True
        while keep_running:
            checkpoint = route.observe([10])
            session.frame(20)
            key = screen.show(frame, [], voice, session,
                              main.view_state(30, 20, voice, checkpoint, "ok", route, "lounge", False, session))
            keep_running, _ = main._handle_key(key, voice, route, checkpoint, "lounge", session)
            time.sleep(0.005)
    screen.close()
    session.close()
    return session.id


class AppCase(unittest.TestCase):
    def setUp(self) -> None:
        self.application = QApplication.instance() or QApplication([])
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        for patch in (mock.patch.multiple(config, LOG_DIR=folder.name, SPEECH_RATE=200, REPEAT_COOLDOWN_S=5.0, PATH_HALF_WIDTH_M=0.35, AUTO_CONFIRM_S=1.0,
                                          MARKER_CONFIRM_MAX_M=2.1),
                      mock.patch.dict(os.environ)):
            patch.start()
            self.addCleanup(patch.stop)

    def until(self, condition, seconds: float = 5) -> None:
        end = time.monotonic() + seconds
        while not condition():
            self.assertLess(time.monotonic(), end, "took too long")
            self.application.processEvents()
            time.sleep(0.002)

    def answer(self, button):
        return mock.patch.object(QMessageBox, "question", return_value=button)


class OptionsTests(AppCase):
    def test_choices_become_the_options_of_main(self) -> None:
        options = Options(route="basic", source="-odd name.avi", tester="P1", phone=False, distance=True, voice=False,
                          marker_cm=12.5, camera=2, speech_rate=180, cooldown_s=9, confirm_m=1.5, auto_confirm=False)
        args = main.parse_args(options.arguments())
        self.assertEqual((args.route, args.source, args.tester, args.phone, args.distance, args.no_voice, args.marker_cm),
                         ("basic", "-odd name.avi", "P1", False, True, True, 12.5))
        options.apply()
        self.assertEqual((main.camera_index_from_env(), config.SPEECH_RATE, config.MARKER_CONFIRM_MAX_M,
                          config.AUTO_CONFIRM_S), (2, 180, 1.5, None))
        with VoiceGuidance(PrintBackend) as voice:
            self.assertEqual(voice.manager.config.cooldown_s, 9)

    def test_centre_width_changes_the_zone_and_the_lines(self) -> None:
        box = (365, 60, 425, 216)  # a person about 3 m away, right of straight ahead
        self.assertEqual(Options().centre_m, 0.7)
        found = []
        for width in (0.7, 1.6):
            Options(centre_m=width).apply()
            found.append((zone_for_object("person", box, 640), zone_lines()[1][1]))
        (narrow, thin), (wide, broad) = found
        self.assertEqual((narrow, wide), ("right", "centre"))
        self.assertLess(broad[0], thin[0])

    def test_last_choices_are_kept_but_not_the_private_ones(self) -> None:
        Options(route="basic", source="http://user:secret@camera", tester="P1", marker_cm=12).save()
        with open(Options.path(), encoding="utf-8") as file:
            self.assertNotIn("secret", file.read())
        loaded = Options.load()
        self.assertEqual((loaded.route, loaded.marker_cm, loaded.source, loaded.tester), ("basic", 12, "", ""))

    def test_damaged_file_gives_the_defaults(self) -> None:
        for text in ("{", "[1]", '{"camera": "x", "phone": 3}'):
            with open(Options.path(), "w", encoding="utf-8") as file:
                file.write(text)
            self.assertEqual(Options.load(), Options())


class WindowTests(AppCase):
    def setUp(self) -> None:
        super().setUp()
        self.window = MainWindow()
        self.window.resize(1400, 800)
        self.window.show()
        self.addCleanup(self.window.deleteLater)
        self.live = self.window.live_page

    def start(self, run=small_run) -> None:
        patch = mock.patch.object(main, "run", run)
        patch.start()
        self.addCleanup(patch.stop)
        self.window.start_page.tester.setText("P7")
        self.window.start_page.start_button.click()

    def test_a_whole_session_with_the_buttons(self) -> None:
        self.start()
        self.assertFalse(self.live.confirm.isEnabled())
        self.until(lambda: self.live.confirm.isEnabled())
        self.assertFalse(self.live.choose_left.isEnabled())  # not at the junction
        self.assertFalse(self.live.picture.pixmap().isNull())
        self.live.confirm.click()
        self.until(lambda: "1 of 4" in self.live.route_title.text())
        self.assertFalse(self.live.confirm.isEnabled())
        self.assertIn("junction is ahead", self.live.speech.text())
        self.live.toggle_analysis()
        self.until(lambda: self.live.results._table.isVisibleTo(self.live.results))
        self.live.mute.click()
        self.until(lambda: "Unmute" in self.live.mute.text())
        with self.answer(NO):
            self.live.stop_button.click()
        self.assertIsNotNone(self.window.run)
        with self.answer(YES):
            self.live.stop_button.click()
        self.until(lambda: self.window.run is None)
        page = self.window.sessions_page
        self.assertIs(self.window.pages.currentWidget(), self.window.start_page)
        next(b for b in self.window.start_page.findChildren(QPushButton) if b.text() == "Past sessions").click()
        self.assertIs(self.window.pages.currentWidget(), page)
        self.assertEqual([page.table.item(0, c).text() for c in (2, 4, 5)], ["lounge", "P7", "1 of 4"])

    def test_reset_asks_first(self) -> None:
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        self.live.confirm.click()
        self.until(lambda: "1 of 4" in self.live.route_title.text())
        with self.answer(NO):
            self.live.reset.click()
        with self.answer(YES):
            self.live.reset.click()
        self.until(lambda: "0 of 4" in self.live.route_title.text())
        self.window.stop()
        self.until(lambda: self.window.run is None)

    def test_a_failure_is_shown_and_a_new_start_is_possible(self) -> None:
        def broken(args, screen):
            raise RuntimeError("No frame from camera")

        with mock.patch("traceback.print_exc"):
            self.start(broken)
            self.until(lambda: self.window.run is None)
        self.assertIs(self.window.pages.currentWidget(), self.window.start_page)
        self.assertIn("No frame from camera", self.window.start_page.error.text())
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        self.window.stop()
        self.until(lambda: self.window.run is None)

    def test_closing_stops_the_guidance_first(self) -> None:
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        run = self.window.run
        with self.answer(NO):
            self.window.close()
        self.assertTrue(self.window.isVisible())
        with self.answer(YES):
            self.window.close()
        self.until(lambda: not self.window.isVisible())
        self.assertTrue(run.wait(2))

    def test_close_button_on_every_page_and_ctrl_q(self) -> None:
        for page in (self.window.start_page, self.window.live_page, self.window.sessions_page):
            self.window.show()
            next(b for b in page.findChildren(QPushButton) if b.text() == "Close app").click()
            self.assertFalse(self.window.isVisible())
        self.window.show()
        self.window.activateWindow()
        QTest.qWaitForWindowActive(self.window)
        QTest.keyClick(self.window, Qt.Key.Key_Q, Qt.KeyboardModifier.ControlModifier)
        self.assertFalse(self.window.isVisible())

    def test_voice_off_is_shown_and_the_message_is_the_latest(self) -> None:
        self.window.start_page.voice.setChecked(False)
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        self.assertIn("Voice off", self.live.voice_state.text())
        self.live.confirm.click()
        self.until(lambda: "junction is ahead" in self.live.speech.text())
        self.assertEqual(self.live.speech_title.text(), "LATEST MESSAGE")
        self.assertIn(self.live.speech.text(), self.live.recent.text().split("\n\n")[0])  # the newest in the list
        self.window.stop()
        self.until(lambda: self.window.run is None)

    def test_panel_sizes_can_be_changed_and_are_kept(self) -> None:
        self.window.pages.setCurrentWidget(self.live)
        self.application.processEvents()
        self.assertEqual(self.live.panels.sizes()[::2], [330, 380])
        self.live.panels.setSizes([450, 500, 300])
        left, _, right = self.live.panels.sizes()
        self.assertGreater(left, 330)
        self.assertLess(right, 380)
        self.live.rows.setSizes([400, 250])
        height = self.live.rows.sizes()[1]
        self.assertGreater(height, 200)
        self.live.save_sizes()
        again = MainWindow()
        self.addCleanup(again.deleteLater)
        again.resize(1400, 800)
        again.show()
        again.pages.setCurrentWidget(again.live_page)
        self.application.processEvents()
        self.assertEqual(again.live_page.panels.sizes()[::2], [left, right])
        self.assertEqual(again.live_page.rows.sizes()[1], height)

    def test_centre_width_can_be_changed_while_guiding(self) -> None:
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        self.live.wider.click()
        self.live.wider.click()
        self.assertEqual(self.live.centre_width.text(), "0.9 m")
        self.until(lambda: config.PATH_HALF_WIDTH_M == 0.45)
        for _ in range(10):
            self.live.narrower.click()  # stops at the smallest width
        self.until(lambda: config.PATH_HALF_WIDTH_M == 0.2)
        self.assertFalse(self.live.narrower.isEnabled())
        self.assertEqual(Options.load().centre_m, 0.4)
        self.window.stop()
        self.until(lambda: self.window.run is None)
        with closing(open_results(self.window.sessions_page.database())) as db:
            events = [name for (name,) in db.execute("SELECT event FROM events")]
        self.assertEqual(events[-1], "centre_width 0.4")

    def test_unmute_button_is_a_reminder(self) -> None:
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        for text, look in (("Unmute  (M)", "warning"), ("Mute  (M)", "")):
            self.live.mute.click()
            self.until(lambda: self.live.mute.text() == text)
            self.assertEqual(self.live.mute.objectName(), look)
        self.window.stop()
        self.until(lambda: self.window.run is None)

    def open_routes(self, route: str):
        start, page = self.window.start_page, self.window.routes_page
        start.route.setCurrentIndex(start.route.findData(route))
        next(b for b in start.findChildren(QPushButton) if b.text() == "Edit routes").click()
        self.assertIs(self.window.pages.currentWidget(), page)
        return start, page

    def cell(self, row: int, column: int):
        return self.window.routes_page.table.cellWidget(row, column)

    def test_making_a_route_and_choosing_it(self) -> None:
        start, page = self.open_routes("none")
        page.new_route.click()
        self.assertEqual(page.table.rowCount(), 2)  # a start and a destination are ready
        page.add_step.click()  # goes before the destination
        self.cell(1, 1).setText("Lift")
        self.cell(1, 2).setText("70")
        self.cell(1, 3).setText("")  # None
        self.cell(1, 4).setCurrentText("Confirmed. Go to the cafe.")
        page.route_name.setText("")
        page.save_route.click()
        self.assertEqual((page.message.text(), page.message.objectName()), ("Type a name for the route.", "error"))
        page.route_name.setText("Reading room")
        with self.answer(NO):
            page._go_back()  # not saved yet
            self.window.close()
        self.assertTrue(self.window.isVisible())
        self.assertIs(self.window.pages.currentWidget(), page)
        page.save_route.click()
        self.assertEqual(RouteStore().steps("Reading room")[1], Step("Lift", "", (70,), None, "Confirmed. Go to the cafe."))
        page.table.selectRow(2)
        page.move_up.click()  # the destination is no longer the last
        self.assertEqual([s.confirmed for s in page._steps][1:],
                         ["Confirmed. Continue straight ahead.", "Confirmed. Go to the cafe."])
        page.load("Reading room")
        page._go_back()  # saved, so no question
        self.assertEqual(start.options().route, "Reading room")
        self.assertEqual([start.route.itemData(i) for i in range(4)], ["lounge", "basic", "Reading room", "none"])
        page.load("Reading room")
        with self.answer(YES):
            page.delete_route.click()
        page._go_back()
        self.assertNotIn("Reading room", [start.route.itemData(i) for i in range(start.route.count())])

    def test_a_new_route_with_a_junction_has_a_button_for_each_side(self) -> None:
        start, page = self.open_routes("none")
        page.new_route.click()
        page.add_junction.click()
        self.assertEqual(len(page._steps[1].markers), 3)
        self.cell(1, 2).setText("20 + 35")
        self.assertFalse(self.cell(1, 2).validator().validate("1 + 2 + 3 + 4", 0)[0] == QValidator.State.Acceptable)
        self.assertEqual(self.cell(1, 2).validator().validate("1 + 2 + 80", 0)[0], QValidator.State.Acceptable)
        page.table.selectRow(1)
        page.add_step.click()  # below the junction itself: a side step, so that it stays the junction
        self.assertEqual(page._steps[2].path, "left")
        page.remove_step.click()
        page.table.selectRow(2)
        page.add_step.click()  # below a left step: another left step
        self.assertEqual([s.path for s in page._steps], ["", "", "left", "left", "centre", "right", ""])
        page.save_route.click()
        self.assertEqual(page.message.objectName(), "good", page.message.text())
        self.assertEqual(page._steps[1].seen, "Junction ahead. Choose left, centre or right.")
        page.table.selectRow(5)
        page.remove_step.click()
        page.save_route.click()
        self.assertEqual(page._steps[1].seen, "Junction ahead. Choose left or centre.")
        self.assertEqual(RouteStore().steps("My route 1")[1].markers, (20, 35))
        page._go_back()
        self.start()
        self.until(lambda: self.live.confirm.isEnabled())
        self.assertEqual([w.isVisible() for w in self.live.choose.values()], [True, True, False])
        self.window.stop()
        self.until(lambda: self.window.run is None)

    def test_built_in_routes_can_be_changed_and_restored(self) -> None:
        _, page = self.open_routes("lounge")
        original = RouteStore().steps("lounge")
        self.assertEqual((page.table.rowCount(), self.cell(1, 2).text()), (8, "20 + 30"))
        self.assertEqual((self.cell(2, 2).text(), self.cell(2, 2).placeholderText()), ("", "None"))
        self.cell(2, 2).setText("45")  # a None cell can be filled
        self.cell(2, 3).setText("Left sign ahead.")
        self.cell(0, 1).setText("Main door")
        page.save_route.click()
        steps = RouteStore().steps("lounge")
        self.assertEqual((steps[2].markers, steps[2].seen, steps[0].name), ((45,), "Left sign ahead.", "Main door"))
        with self.answer(YES):
            page.delete_route.click()
        self.assertEqual((RouteStore().steps("lounge"), RouteStore().changed("lounge")), (original, False))

    def test_new_route_from_the_list_on_the_start_page(self) -> None:
        start, page = self.window.start_page, self.window.routes_page
        start.route.setCurrentIndex(start.route.findData("basic"))
        start.route.activated.emit(start.route.currentIndex())
        last = start.route.count() - 1
        self.assertEqual(start.route.itemText(last), "New route...")
        start.route.setCurrentIndex(last)
        start.route.activated.emit(last)
        self.assertIs(self.window.pages.currentWidget(), page)
        self.assertEqual((page.route, page.table.rowCount()), ("", 2))
        page._go_back()
        self.assertEqual(start.options().route, "basic")

    def test_cooldown_choice_is_used(self) -> None:
        self.window.start_page.cooldown.setValue(12)
        self.assertEqual(self.window.start_page.options().cooldown_s, 12)

    def test_video_needs_a_file(self) -> None:
        self.window.start_page.input.setCurrentIndex(1)
        self.window.start_page.start_button.click()
        self.assertIsNone(self.window.run)
        self.assertIn("Choose a video", self.window.start_page.error.text())

    def test_sessions_page_without_results(self) -> None:
        self.window.show_sessions()
        self.assertEqual(self.window.sessions_page.note.text(), "No sessions yet.")
        self.assertFalse(self.window.sessions_page.export_button.isEnabled())


class ThreadTests(AppCase):
    def test_guidance_does_not_wait_for_a_window_that_shows_nothing(self) -> None:
        run = GuidanceRun(Options(phone=False))
        with mock.patch.object(main, "run", small_run):
            run.start()
            self.until(lambda: run.screen.latest is not None and run.screen.latest.number > 20)
            run.stop()
            self.assertTrue(run.wait(5))


if __name__ == "__main__":
    unittest.main()
