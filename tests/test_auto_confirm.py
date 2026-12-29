"""Automatic confirmation of checkpoints near their marker (no camera, YOLO or audio)."""
import unittest

from src.navigation.auto_confirm import AutoConfirm
from src.navigation.lounge import LoungeRoute


class AutoConfirmTests(unittest.TestCase):
    def setUp(self) -> None:
        self.route = LoungeRoute()
        self.auto = AutoConfirm(hold_s=1.0)
        self.now = 100.0

    def see(self, markers, seconds: float, too_far: bool = False, muted: bool = False) -> int:
        """Show markers at 10 frames per second; return how often a checkpoint was confirmed."""
        confirmed = 0
        for _ in range(round(seconds * 10)):
            self.now += 0.1
            event = {**self.route.observe(markers), "too_far": too_far}
            if self.auto.update(event, muted, self.now):
                self.assertTrue(self.route.confirm(event["expected"]))
                confirmed += 1
        return confirmed

    def test_confirms_once_after_a_second_nearby(self) -> None:
        self.assertEqual(self.see([10], 0.9), 0)
        self.assertEqual(self.see([10], 5), 1)
        self.assertEqual(self.route.state, "choice")

    def test_far_marker_and_wrong_marker_never_count(self) -> None:
        self.assertEqual(self.see([10], 5, too_far=True), 0)
        self.assertEqual(self.see([50], 5), 0)
        self.assertEqual(self.see([10], 0.8), 0)  # the time before did not count

    def test_junction_waits_for_the_wearer(self) -> None:
        self.see([10], 2)
        self.assertEqual(self.see([20, 30], 10), 0)
        self.assertEqual(self.route.state, "choice")
        self.assertIsNotNone(self.route.choose("right"))
        self.assertEqual(self.see([50], 2), 1)
        self.assertEqual(self.see([60], 2), 1)
        self.assertEqual(self.route.state, "complete")

    def test_dead_end_and_way_back(self) -> None:
        self.see([10], 2)
        self.see([20, 30], 1)
        self.route.choose("left")
        self.assertEqual(self.see([40], 2), 1)
        self.assertEqual(self.see([20, 30], 2), 1)
        self.assertEqual(self.route.state, "turn")

    def test_nothing_while_muted(self) -> None:
        self.assertEqual(self.see([10], 5, muted=True), 0)
        self.assertEqual(self.see([10], 0.8), 0)
        self.assertEqual(self.see([10], 0.5), 1)

    def test_a_missed_frame_is_allowed_but_a_glance_is_not(self) -> None:
        self.see([10], 0.6)
        self.see([], 0.3)
        self.assertEqual(self.see([10], 0.5), 1)
        self.route.reset()
        self.see([10], 0.6)
        self.see([], 1)
        self.assertEqual(self.see([10], 0.9), 0)

    def test_can_be_switched_off(self) -> None:
        self.auto = AutoConfirm(hold_s=None)
        self.assertEqual(self.see([10], 5), 0)
        self.assertFalse(self.auto.counting)


if __name__ == "__main__":
    unittest.main()
