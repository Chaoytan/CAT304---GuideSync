"""Tests for choosing the camera index (no camera needed)."""
import os
import unittest
from unittest import mock

import cv2

from src.capture import Camera, camera_index_from_env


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


class CameraSizeTests(unittest.TestCase):
    def open_with(self, camera: Camera, width: int, height: int) -> bool:
        size = {cv2.CAP_PROP_FRAME_WIDTH: width, cv2.CAP_PROP_FRAME_HEIGHT: height}
        device = mock.Mock(**{"isOpened.return_value": True, "get.side_effect": size.get})
        with mock.patch("src.capture.cv2.VideoCapture", return_value=device):
            return camera._open()

    def test_a_smaller_webcam_is_accepted(self) -> None:
        self.assertTrue(self.open_with(Camera(0), 1280, 720))

    def test_a_reopened_camera_must_keep_its_size(self) -> None:
        camera = Camera(1)
        self.assertTrue(self.open_with(camera, 1920, 1080))
        self.assertFalse(self.open_with(camera, 1280, 720))
        self.assertIn("wrong camera", camera.last_open_error)
        self.assertTrue(self.open_with(camera, 1920, 1080))


if __name__ == "__main__":
    unittest.main()
