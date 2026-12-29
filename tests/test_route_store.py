"""The routes made or changed in the app, and guidance along them."""
import os
import random
import tempfile
import unittest
from contextlib import closing, redirect_stderr
from io import StringIO
from unittest import mock

import main
from src import config, dashboard, route_store
from src.navigation.direction_checkpoint import Route
from src.navigation.lounge import LoungeRoute
from src.navigation.step_route import Step, StepRoute
from src.phone_remote import buttons_for_route
from src.route_store import RouteError, RouteStore
from src.session_store import SessionStore, find_sessions, open_results

DOOR = Step("Door", "", (1,), "Door ahead.", "Confirmed. Go on.")
CROSSING = Step("Crossing", "", (3, 4), "Crossing. Choose left or right.", None)
LEFT = Step("Left chosen", "left", (), None, "Left it is.")
SHOP = Step("Shop", "left", (5,), "Shop ahead.", None)
CENTRE = Step("Centre chosen", "centre", (), None, "Straight on.")
RIGHT = Step("Right chosen", "right", (), None, "Right it is.")
CAFE = Step("Cafe", "", (2,), "Cafe ahead.", "You are there.")
STEPS = [DOOR, CROSSING, LEFT, SHOP, RIGHT, CAFE]


class StoreCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patch = mock.patch.object(config, "LOG_DIR", folder.name)
        patch.start()
        self.addCleanup(patch.stop)
        self.store = RouteStore()


class RouteStoreTests(StoreCase):
    def test_reading_does_not_make_a_file(self) -> None:
        self.assertEqual((self.store.routes(), self.store.changed("lounge")), ([], False))
        self.assertEqual((len(self.store.steps("lounge")), len(self.store.steps("basic"))), (8, 3))
        self.assertFalse(os.path.exists(self.store.path))

    def test_steps_are_kept_and_empty_cells_are_null(self) -> None:
        self.store.save("Mine", [STEPS[0]._replace(name=" Front  door "), *STEPS[1:]])
        self.assertEqual(self.store.steps("Mine"), [DOOR._replace(name="Front door"), *STEPS[1:]])
        with closing(open_results(self.store.path)) as db:
            rows = db.execute("SELECT path, marker_ids, seen, confirmed FROM route_steps ORDER BY position").fetchall()
        self.assertEqual(rows[1], (None, "3 + 4", CROSSING.seen, None))
        self.assertEqual(rows[2], ("left", None, None, "Left it is."))

    def test_rename_and_delete_keep_the_results(self) -> None:
        self.store.save("Old", STEPS)
        self.store.save("New", [DOOR, CAFE], old_name="Old")
        self.assertEqual((self.store.routes(), len(self.store.steps("New"))), (["New"], 2))
        SessionStore(self.store.path, route="New", checkpoints_total=2).close()
        self.store.delete("New")
        self.assertEqual(self.store.routes(), [])
        with closing(open_results(self.store.path)) as db:
            self.assertEqual([a.route for a in find_sessions(db, True, None)], ["New"])

    def test_wrong_routes_are_refused_and_change_nothing(self) -> None:
        self.store.save("Mine", STEPS)
        for name in ("", "Lounge", "none", "basic", "MINE"):
            with self.subTest(name=name), self.assertRaises(RouteError):
                self.store.save(name, STEPS)
        for text, steps in (
            ("at least 2", [DOOR]),
            ("first step", [LEFT, DOOR, CAFE]),
            ("first step", [DOOR._replace(markers=()), DOOR, CAFE]),
            ("no name", [DOOR, CAFE._replace(name=" ")]),
            ("no message", [DOOR, CAFE._replace(seen="...", confirmed=" ")]),
            ("twice", [DOOR, CAFE._replace(markers=(2, 2))]),
            ("0 to 99", [DOOR, CAFE._replace(markers=(100,))]),
            ("same marker", [DOOR, CAFE._replace(markers=(1,))]),
            ("same marker", [DOOR, CROSSING, SHOP._replace(markers=(4,)), RIGHT, CAFE]),
            ("same marker", [DOOR, CROSSING, SHOP, RIGHT, CAFE._replace(markers=(3,))]),  # on the right path
            ("at least 2 of", [DOOR, CROSSING, LEFT, CAFE]),
            ("too many markers", [DOOR, CAFE._replace(markers=(2, 3, 4, 5))]),
            ("asks for a choice", [DOOR, CROSSING._replace(seen=None, confirmed="Go."), LEFT, RIGHT, CAFE]),
        ):
            with self.subTest(text=text), self.assertRaisesRegex(RouteError, text):
                self.store.save("Mine", steps, old_name="Mine")
        self.assertEqual(self.store.steps("Mine"), STEPS)

    def test_built_in_routes_can_be_changed_and_restored(self) -> None:
        for name, original in (("basic", Route), ("lounge", LoungeRoute)):
            with self.subTest(name=name):
                self.assertIsInstance(main._init_route(name)[0], original)
                steps = self.store.steps(name)
                self.store.save(name, [steps[0]._replace(markers=(11,)), *steps[1:]], old_name=name)
                route, _, mode = main._init_route(name)
                self.assertEqual((route.observe([11])["status"], mode), ("expected_visible", name))
                self.assertEqual(self.store.routes(), [])
                self.store.delete(name)
                self.assertIsInstance(main._init_route(name)[0], original)

    def test_a_file_from_before_the_centre_path_is_upgraded(self) -> None:
        old = route_store._SCHEMA.replace("'left', 'centre', 'right'", "'left', 'right'")
        with mock.patch.object(route_store, "_SCHEMA", old), mock.patch.object(route_store, "_allow_centre"):
            self.store.save("Mine", STEPS)
            with self.assertRaises(RouteError):  # the old table refuses it
                self.store.save("New", [DOOR, CROSSING, LEFT, CENTRE, CAFE])
        self.assertEqual(self.store.steps("Mine"), STEPS)
        self.store.save("New", [DOOR, CROSSING, LEFT, CENTRE, CAFE])
        self.assertEqual((self.store.steps("Mine"), self.store.sides("New")), (STEPS, ("left", "centre")))
        self.store.delete("Mine")
        with closing(open_results(self.store.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM route_steps").fetchone(), (5,))

    def test_a_damaged_database_leaves_the_built_in_routes(self) -> None:
        with open(self.store.path, "w", encoding="utf-8") as file:
            file.write("this is not a database, but it is long enough to be read as one " * 20)
        with mock.patch("builtins.print"):
            self.assertIsInstance(main._init_route("lounge")[0], LoungeRoute)
            self.assertIsInstance(main._init_route("basic")[0], Route)

    def test_mode_and_command_line(self) -> None:
        self.store.save("Mine", STEPS)
        self.store.save("Straight", [DOOR, CAFE])
        self.assertEqual([self.store.mode(r) for r in ("none", "basic", "lounge", "Mine", "Straight")],
                         ["none", "basic", "lounge", "lounge", "basic"])
        self.assertIn("left", buttons_for_route(self.store.mode("Mine")))
        self.assertEqual(main.parse_args(["--route=Mine"]).route, "Mine")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main.parse_args(["--route", "nowhere"])


class StepRouteTests(StoreCase):
    def confirm(self, route: StepRoute, *markers: int) -> str:
        event = route.observe(markers)
        self.assertEqual(event["status"], "expected_visible")
        self.assertTrue(route.confirm(event["expected"]))
        self.assertFalse(route.confirm(event["expected"]))
        return route.confirmation["text"]

    def test_both_sides_of_a_junction(self) -> None:
        for side, said, names in (("left", "Left it is.", ["Door", "Crossing", "Shop", "Cafe"]),
                                  ("right", "Right it is.", ["Door", "Crossing", "Cafe"])):
            with self.subTest(side=side):
                route = StepRoute(STEPS)
                self.assertEqual(self.confirm(route, 1), "Confirmed. Go on.")
                self.assertEqual(route.observe([3])["status"], "partial_junction")
                self.assertIsNone(route.choose(side))
                self.assertEqual(route.observe([4, 3])["status"], "choice_visible")
                self.assertFalse(route.confirm(3))
                chosen = route.choose(side)
                self.assertEqual((chosen["text"], chosen["stop"], chosen["wrong_turn"]), (said, "Crossing", False))
                self.assertEqual([name for name, _ in route.progress()], names)
                if side == "left":
                    self.assertEqual(self.confirm(route, 5), "Confirmed.")
                self.assertEqual(self.confirm(route, 2), "You are there.")
                self.assertEqual(route.observe([2])["status"], "complete")

    def test_a_junction_with_three_markers_and_a_centre_path(self) -> None:
        shop = SHOP._replace(path="centre")
        for side, said in (("left", "Left it is."), ("centre", "Straight on."), ("right", "Right it is.")):
            route = StepRoute([DOOR, CROSSING._replace(markers=(3, 4, 6)), LEFT, CENTRE, shop, RIGHT, CAFE])
            self.confirm(route, 1)
            self.assertEqual(route.observe([3, 6])["status"], "partial_junction")
            self.assertEqual(route.observe([6, 4, 3])["choices"], ("left", "centre", "right"))
            self.assertEqual(route.choose(side)["text"], said)
            if side == "centre":
                self.confirm(route, 5)
            self.assertEqual(self.confirm(route, 2), "You are there.")

    def test_a_side_that_is_not_there_cannot_be_chosen(self) -> None:
        route = StepRoute([DOOR, CROSSING, LEFT, CENTRE, CAFE])
        self.confirm(route, 1)
        event = route.observe([3, 4])
        self.assertIn("press L or E", dashboard.route_hint(event)[0])
        voice = mock.Mock(muted=False)
        self.assertIs(main._handle_key(ord("r"), voice, route, event, "lounge")[1], event)
        self.assertEqual(main._handle_key(ord("e"), voice, route, event, "lounge")[1]["name"], "centre")

    def test_every_cell_of_a_step_is_used(self) -> None:
        route = StepRoute([DOOR, CROSSING._replace(confirmed="Chosen."), LEFT._replace(markers=(7,), seen="Left sign."), RIGHT,
                           Step("Tip", "", (), "Mind the step.", "Hold the rail."), CAFE._replace(markers=(2, 8), seen=None)])
        self.confirm(route, 1)
        route.observe([3, 4])
        self.assertEqual(route.choose("left")["text"], "Chosen.")
        self.assertEqual(route.observe([7])["text"], "Left sign.")
        self.assertEqual(self.confirm(route, 7), "Left it is. Mind the step. Hold the rail.")
        self.assertEqual(route.observe([2])["status"], "partial_junction")
        self.assertIsNone(route.observe([2, 8])["text"])
        self.confirm(route, 2, 8)

    def test_routes_can_end_on_two_sides(self) -> None:
        route = StepRoute([DOOR, CROSSING, SHOP, CAFE._replace(path="right")])
        self.confirm(route, 1)
        route.observe([3, 4])
        self.assertEqual(route.choose("right")["text"], "Right chosen.")
        self.confirm(route, 2)
        self.assertEqual(route.observe([])["status"], "complete")
        self.assertTrue(all(state == "done" for _, state in route.progress()))

    def test_the_same_as_the_original_routes(self) -> None:
        views = ([], [10], [20], [30], [20, 30], [40], [50], [60], [99], [10, 20], [20, 30, 50], [30, 50])
        chance = random.Random(1)
        for name, old in (("basic", Route()), ("lounge", LoungeRoute())):
            new = StepRoute(self.store.steps(name))
            for turn in range(6000):
                if turn % 80 == 0:
                    old.reset()
                    new.reset()
                view = chance.choice(views)
                a, b = old.observe(view), new.observe(view)
                a["status"] = a["status"].replace("already_confirmed", "out_of_order")
                self.assertEqual([a[k] for k in ("status", "text", "expected", "seen")],
                                 [b[k] for k in ("status", "text", "expected", "seen")])
                if chance.random() < 0.7:
                    self.assertEqual(old.confirm(a["expected"]), new.confirm(a["expected"]))
                    self.assertEqual((old.confirmation or {}).get("text"), (new.confirmation or {}).get("text"))
                elif name == "lounge":
                    side = chance.choice(("left", "right"))
                    x, y = old.choose(side), new.choose(side)
                    self.assertEqual(x and (x["text"], old.state == "dead_end"), y and (y["text"], y["wrong_turn"]))
                self.assertEqual(old.progress(), new.progress())


if __name__ == "__main__":
    unittest.main()
