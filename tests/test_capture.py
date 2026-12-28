"""Tests for choosing the camera index (no camera needed)."""
import os
import unittest
from unittest import mock

from src.capture import camera_index_from_env


class CameraIndexTests(unittest.TestCase):
    def index(self, **env) -> int:
        with mock.patch.dict(os.environ, env):
            if "CAM_INDEX" not in env:
                os.environ.pop("CAM_INDEX", None)
            return camera_index_from_env()

    def test_default_is_one(self) -> None:
        self.assertEqual(self.index(), 1)
        self.assertEqual(self.index(CAM_INDEX=""), 1)

    def test_environment_variable_overrides_the_default(self) -> None:
        self.assertEqual(self.index(CAM_INDEX="0"), 0)

    def test_invalid_value_is_an_error(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "whole number"):
            self.index(CAM_INDEX="usb")


if __name__ == "__main__":
    unittest.main()
