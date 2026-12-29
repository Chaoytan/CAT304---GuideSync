import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src import dashboard
from src.dashboard import _overlaps, _place_label, route_hint, _text_width, visible_steps, _wrap, draw, keys_for_route
from src.detection_types import Detection
from src.navigation.direction_checkpoint import Route
from src.navigation.lounge import LoungeRoute

CUE = {
    "status": "expected_visible",
    "expected": 10,
    "seen": [10],
    "text": "Entrance marker identified. This is the start of the demonstration route.",
}


def black(height: int = 1080, width: int = 1920) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def has_colour(image: np.ndarray, colour) -> bool:
    return bool((image == np.array(colour, dtype=np.uint8)).all(axis=2).any())


class TestPicture(unittest.TestCase):
    def test_boxes_are_scaled_and_the_frame_is_not_changed(self):
        frame = black()
        # 640x360 box (100, 50, 200, 150) scales 3x to (300, 150, 600, 450) on 1920x1080
        out = draw(frame, [Detection(1, 1.0, "person", 0.91, (100.0, 50.0, 200.0, 150.0), "left")])
        self.assertEqual(int(frame.sum()), 0)
        picture = out[:1080, out.shape[1] - 1920:]
        for x, y in ((300, 300), (600, 300), (450, 450)):  # left, right and bottom edges
            self.assertEqual(tuple(picture[y, x]), dashboard.PRIORITY_COLOURS["high"])
        self.assertEqual(tuple(picture[300, 450]), (0, 0, 0))

    def test_picture_is_not_covered_by_the_panel_or_message(self):
        for height, width in ((1080, 1920), (1920, 1080)):
            with self.subTest(size=(width, height)):
                out = draw(np.full((height, width, 3), 90, dtype=np.uint8), [], checkpoint=CUE)
                picture = out[:height, out.shape[1] - width:]
                self.assertTrue((picture[:height - 100, :width // 4] == 90).all())

    def test_small_video_is_enlarged(self):
        out = draw(black(480, 640), [])
        self.assertGreater(out.shape[0], dashboard.MIN_PICTURE_HEIGHT)

    def test_red_is_used_only_when_the_camera_is_lost(self):
        frame = np.full((1080, 1920, 3), 200, dtype=np.uint8)
        person = [Detection(1, 1.0, "person", 0.9, (100, 50, 200, 150), "left")]
        ok, lost = draw(frame, person, muted=True), draw(frame, person, camera_status="lost")
        self.assertFalse(has_colour(ok, dashboard.ERROR))
        self.assertTrue(has_colour(lost, dashboard.ERROR))
        self.assertLess(int(lost[10, -10, 0]), 100)  # the frozen picture is dimmed
        self.assertFalse(has_colour(lost, dashboard.PRIORITY_COLOURS["high"]))  # no old boxes

    def test_broken_voice_is_shown_in_red(self):
        def red(**kwargs):
            return has_colour(draw(black(), [], **kwargs), dashboard.ERROR)

        self.assertFalse(red(muted=True))
        self.assertTrue(red(muted=True, voice_failed=True))

    def test_labels_stay_in_the_picture_and_do_not_overlap(self):
        taken = []
        for box in ((1800, 300, 1919, 900), (1800, 300, 1900, 800), (1790, 305, 1910, 600), (0, 0, 50, 1079), (5, 0, 60, 90)):
            place = _place_label(box, (400, 42), (1920, 1080), taken)
            self.assertTrue(0 <= place[0] and place[2] <= 1920 and 0 <= place[1] and place[3] <= 1080, place)
            self.assertFalse(any(_overlaps(place, other) for other in taken), place)
            taken.append(place)


class TestWindow(unittest.TestCase):
    def test_view_fits_the_window_without_stretching(self):
        view = np.full((1000, 2000, 3), 200, dtype=np.uint8)
        for width, height in ((1920, 1080), (1000, 1000), (2560, 600)):
            with self.subTest(size=(width, height)):
                out = dashboard.fit_to_size(view, width, height)
                self.assertEqual(out.shape, (height, width, 3))
                shown = (out == 200).all(axis=2)
                self.assertEqual(int(shown.any(axis=0).sum()), 2 * int(shown.any(axis=1).sum()))

    def test_webcam_source_asks_for_full_hd_but_a_stream_does_not(self):
        import main

        for source, asks in (("0", True), ("http://camera/video", False)):
            with self.subTest(source=source), patch.object(main.cv2, "VideoCapture") as capture:
                capture.return_value.read.return_value = (True, black(10, 10))
                camera = main._SourceCapture(source)
                camera.start()
                camera.stop()
                sizes = [c.args for c in capture.return_value.set.call_args_list]
                self.assertEqual((main.cv2.CAP_PROP_FRAME_WIDTH, 1920) in sizes, asks)


class TestPanel(unittest.TestCase):
    def test_everything_fits_in_the_panel(self):
        longest = [(f"Very long checkpoint name number {i}", "todo") for i in range(12)]
        warning = {"status": "out_of_order", "expected": 40, "seen": [20, 30, 40, 50, 60]}
        for height, width in ((1080, 1920), (1920, 1080), (480, 640)):
            with self.subTest(size=(width, height)):
                out = draw(black(height, width), [], route_mode="lounge", progress=longest, checkpoint=warning)
                s = min(1.4, max(height, dashboard.MIN_PICTURE_HEIGHT) / 1080)
                right_edge = out[:, round(446 * s):round(456 * s)]
                above_numbers = out[-round(80 * s):-round(60 * s), :round(400 * s)]
                for area in (right_edge, above_numbers):
                    self.assertTrue((area == np.array(dashboard.SURFACE)).all())

    def test_cooldowns_are_shown_and_stay_inside_the_bar(self):
        classes = [(name, 5) for name in ("person", "chair", "backpack", "bottle", "dining table")]
        for height, width in ((1080, 1920), (1920, 1080), (480, 640)):
            with self.subTest(size=(width, height)):
                self.assertFalse(has_colour(draw(black(height, width), []), dashboard.WARNING))
                out = draw(black(height, width), [], cooldowns=classes)
                s = min(1.4, max(height, dashboard.MIN_PICTURE_HEIGHT) / 1080)
                bar_top = out.shape[0] - round(144 * s)
                title_row = out[bar_top + round(8 * s):bar_top + round(44 * s)]
                self.assertTrue(has_colour(title_row, dashboard.WARNING))
                self.assertTrue((title_row[:, -round(20 * s):] == np.array(dashboard.SURFACE)).all())

    def test_latest_speech_is_shown_even_when_a_route_marker_is_visible(self):
        def bar(**kwargs):
            return draw(black(), [], **kwargs)[1080:, 460:]

        self.assertTrue(np.array_equal(bar(message="Hello", checkpoint=CUE), bar(message="Hello")))
        self.assertFalse(np.array_equal(bar(message="Hello"), bar(message="Goodbye")))
        self.assertTrue(has_colour(bar(message="Hello", speaking=True), dashboard.ACCENT))
        self.assertFalse(has_colour(bar(message="Hello"), dashboard.ACCENT))

    def test_summary_popup_shows_every_object_and_fits_the_picture(self):
        names = ("Two people", "Three chairs", "Two dining tables", "Two backpacks", "Two bottles")
        text = " ".join(f"{name}, left, centre and right of view." for name in names)
        recent = tuple(("10:00:00", f"Message number {i} that was spoken a moment ago.") for i in range(8))
        for height, width in ((1080, 1920), (1920, 1080), (720, 960)):
            with self.subTest(size=(width, height)):
                with patch.object(dashboard, "_put", wraps=dashboard._put) as put:
                    out = draw(black(height, width), [], summary=(text, recent))
                shown = " ".join(call.args[1] for call in put.call_args_list)
                for name in names:
                    self.assertIn(f"{name}, left, centre and right of view.", shown)
                self.assertIn("Message number 0", shown)
                picture = out[:height, out.shape[1] - width:]
                self.assertTrue(has_colour(picture, dashboard.ACCENT))
                self.assertFalse(has_colour(picture[:10], dashboard.ACCENT))

    def test_only_steps_around_the_current_one_are_listed(self):
        steps = [(str(i), "done" if i < 8 else "current" if i == 8 else "todo") for i in range(12)]
        shown = visible_steps(steps)
        self.assertEqual(len(shown), dashboard.MAX_ROUTE_ROWS)
        self.assertIn(("8", "current"), shown)
        self.assertEqual(visible_steps(steps[:3]), steps[:3])

    def test_wrapped_text_fits(self):
        lines = _wrap(CUE["text"] * 5 + "x" * 200, 40, 500, 2)
        self.assertEqual(len(lines), 2)
        self.assertTrue(lines[-1].endswith("..."))
        for line in lines:
            self.assertLessEqual(_text_width(line, 40), 500)

    def test_every_route_status_has_a_plain_explanation(self):
        basic, lounge = Route(), LoungeRoute()
        events = [basic.observe(ids) for ids in ([], [10], [20], [99], [10, 20])]
        basic.confirm(None)
        basic.observe([10])
        basic.confirm(10)
        events.append(basic.observe([10]))
        basic.index = len(basic.ids)
        events.append(basic.observe([]))
        lounge.observe([10])
        lounge.confirm(10)
        events += [lounge.observe([20]), lounge.observe([20, 30]), lounge.choose("left")]
        self.assertEqual({e["status"] for e in events}, {
            "not_visible", "expected_visible", "out_of_order", "unknown", "ambiguous", "already_confirmed",
            "complete", "partial_junction", "choice_visible", "branch_selected",
        })
        for event in events:
            self.assertNotEqual(route_hint(event), route_hint(None), event["status"])

    def test_marker_that_cannot_be_used_yet_says_why(self):
        event = {"status": "expected_visible", "expected": 10, "seen": [10]}
        self.assertIn("confirming", route_hint(event)[0])
        with patch.object(dashboard.config, "AUTO_CONFIRM_S", None):
            self.assertIn("press C", route_hint(event)[0])
        self.assertIn("unmute", route_hint(event, muted=True)[0])
        self.assertIn("move closer", route_hint({**event, "too_far": True}, muted=True)[0])

    def test_key_guide_lists_only_keys_that_work_for_the_route(self):
        import main

        def letters(route_mode):
            return {letter for key in keys_for_route(route_mode) for letter in key.letters}

        self.assertEqual(letters("none"), set("mvsafq"))
        self.assertEqual(letters("basic"), set("mvsafqcx"))
        self.assertEqual(letters("lounge"), set("mvsafqcxler"))
        for route_mode in ("none", "basic", "lounge"):
            for letter in "abcdefghijklmnopqrstuvwxyz":
                voice, route, session = MagicMock(muted=False, failed=False), MagicMock(), MagicMock()
                with patch.object(main.dashboard, "toggle_full_screen") as full_screen:
                    keep_running, _ = main._handle_key(
                        ord(letter), voice, None if route_mode == "none" else route, {"expected": 10}, route_mode, session
                    )
                works = (not keep_running or full_screen.called
                         or bool(voice.method_calls) or bool(route.method_calls) or bool(session.method_calls))
                self.assertEqual(works, letter in letters(route_mode), (route_mode, letter))


class TestRouteProgress(unittest.TestCase):
    def test_basic_route(self):
        route = Route()
        route.observe([10])
        route.confirm(10)
        self.assertEqual(route.progress(), [("Entrance", "done"), ("Junction A", "current"), ("Room A", "todo")])

    def test_lounge_lists_the_dead_end_only_on_that_branch(self):
        route = LoungeRoute()
        states = {}
        for state in ("entrance", "choice", "dead_end", "return", "turn", "destination", "complete"):
            route.state = state
            states[state] = route.progress()
        self.assertEqual(len(states["choice"]), 4)
        self.assertIn(("Dead end", "current"), states["dead_end"])
        self.assertIn(("Back at first junction", "current"), states["return"])
        self.assertEqual([s for _, s in states["turn"]], ["done", "done", "current", "todo"])
        self.assertTrue(all(s == "done" for _, s in states["complete"]))


class TestShow(unittest.TestCase):
    def test_main_shows_the_dashboard_in_every_route_mode(self):
        import main
        from src.capture import Frame

        voice = MagicMock(muted=False, failed=False)
        voice.summary_popup.return_value = ("Person, centre of view.", [("10:00:00", "Chair, left of view.")])
        voice.manager.latest_speech = ("Person, centre of view.", True)
        for mode in ("none", "basic", "lounge"):
            route = None if mode == "none" else Route() if mode == "basic" else LoungeRoute()
            for status in ("ok", "lost"):
                with self.subTest(mode=mode, status=status), \
                        patch.object(main.cv2, "imshow") as imshow, \
                        patch.object(main.cv2, "waitKey", return_value=ord("q")):
                    checkpoint = route.observe([10]) if route and status == "ok" else None
                    state = main.view_state(24.0, 38.0, voice, checkpoint, status, route, mode)
                    key = main.OpenCvScreen().show(Frame(0, 0.0, black()), [], voice, main.NO_SESSION, state)
                    self.assertEqual(key, ord("q"))
                    imshow.assert_called_once()


if __name__ == "__main__":
    unittest.main()
