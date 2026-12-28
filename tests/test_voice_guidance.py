import time
import unittest

from src.voice_guidance import PrintBackend, VoiceGuidance
from src.detection_types import Detection


def wait_for(predicate, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return False


class TestVoice(unittest.TestCase):
    def make(self, min_gap=0.0):
        self.backend = PrintBackend()
        return VoiceGuidance(backend_factory=lambda: self.backend, min_gap=min_gap).start()

    def test_speaks_decision(self):
        v = self.make()
        v.speak({"message": "Person ahead", "direction": "centre", "priority": "high"})
        self.assertTrue(wait_for(lambda: self.backend.spoken == ["Person ahead"]))
        v.stop()

    def test_muted_does_not_speak(self):
        v = self.make()
        v.mute()
        v.speak("Hello")
        time.sleep(0.2)
        self.assertEqual(self.backend.spoken, [])
        v.unmute()
        v.speak("Hello again")
        self.assertTrue(wait_for(lambda: "Hello again" in self.backend.spoken))
        v.stop()

    def test_object_cooldown_is_reported_and_other_messages_are_not(self):
        v = self.make()
        self.assertEqual(v.object_cooldowns(), [])
        v.speak([Detection(1, time.monotonic(), "chair", 0.9, (10, 10, 50, 50), "left")])
        v.speak("Hello")
        self.assertTrue(v.manager.wait_until_idle(2))
        self.assertEqual(v.object_cooldowns(), [("chair", 5)])
        v.stop()

    def test_none_is_ignored(self):
        v = self.make()
        v.speak(None)
        time.sleep(0.1)
        self.assertEqual(self.backend.spoken, [])
        v.stop()

    def test_detection_whitelist_and_checkpoint_cue(self):
        v = self.make()
        now = time.monotonic()
        v.speak([
            Detection(1, now, "car", 0.9, (10, 10, 50, 50), "centre"),
            Detection(1, now, "person", 0.9, (250, 50, 350, 300), "centre"),
        ])
        self.assertTrue(wait_for(lambda: self.backend.spoken == ["Person, centre of view."]))
        v.speak({
            "status": "expected_visible",
            "seen": [10],
            "expected": 10,
            "text": "Entrance marker identified.",
            "duplicate_key": "checkpoint:10",
        })
        self.assertTrue(wait_for(lambda: "Entrance marker identified." in self.backend.spoken))
        v.stop()


if __name__ == "__main__":
    unittest.main()
