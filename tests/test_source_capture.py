"""Tests for --source: webcams, streams and video files (no camera needed)."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

import main


class FakeLiveCapture:
    """A 100 FPS source that queues unread frames, like a real webcam or stream driver."""

    connected = True

    def __init__(self, _source) -> None:
        self.started, self.count = time.monotonic(), 0

    def isOpened(self) -> bool:
        return self.connected

    def set(self, *_args) -> None:
        pass

    def release(self) -> None:
        pass

    def read(self):
        if not self.connected:
            return False, None
        self.count += 1
        time.sleep(max(0.0, self.started + self.count * 0.01 - time.monotonic()))
        return True, np.full((1, 1, 3), self.count % 250, dtype=np.uint8)


def wait_for(condition, timeout: float = 3.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.005)
    return False


class LiveSourceTests(unittest.TestCase):
    def setUp(self) -> None:
        for patcher in (
            mock.patch.object(main.cv2, "VideoCapture", FakeLiveCapture),
            mock.patch.object(FakeLiveCapture, "connected", True),
            mock.patch.object(main.config, "CAMERA_REOPEN_INTERVAL_S", 0.02),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.camera = main._SourceCapture("0")
        self.camera.start()
        self.addCleanup(self.camera.stop)
        self.assertTrue(wait_for(self.camera.get_latest))

    def test_slow_detection_gets_the_newest_frame_not_a_queued_one(self) -> None:
        first = self.camera.get_latest()
        time.sleep(0.5)  # slow detection
        newest = self.camera.get_latest()
        self.assertGreater(newest.frame_id, first.frame_id + 10)
        self.assertLess(time.monotonic() - newest.timestamp, 0.2)

    def test_lost_source_is_reported_and_comes_back(self) -> None:
        FakeLiveCapture.connected = False
        self.assertTrue(wait_for(lambda: self.camera.status == "lost"))
        FakeLiveCapture.connected = True
        self.assertTrue(wait_for(lambda: self.camera.status == "ok"))

    def test_stop(self) -> None:
        self.camera.stop()
        self.assertEqual(self.camera.status, "stopped")


class VideoFileTests(unittest.TestCase):
    def test_every_frame_is_read_and_the_end_is_reported(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "clip.avi")
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
            for _ in range(5):
                writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            writer.release()
            video = main._SourceCapture(path)
            video.start()
            ids = []
            while (frame := video.get_latest()) is not None:
                ids.append(frame.frame_id)
            self.assertEqual(ids, [0, 1, 2, 3, 4])
            self.assertTrue(video.ended)
            video.stop()


if __name__ == "__main__":
    unittest.main()
