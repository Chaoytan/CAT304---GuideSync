import re
import unittest

from main import run_tick_stream
from src.tts import AdapterOptions, FakeEngine, KIND_OBJECT, SpeechConfig, SpeechManager
from src.voice_guidance import VoiceGuidance
from src import config
from src.detection import PersistenceFilter
from src.fake_detector import DEMO_LENGTH_S, DEMO_SCENARIO, FakeDetector

ALLOWED_PREFIXES = ("person", "chair", "backpack", "bottle", "dining table")


class _FakeEngineVoice(VoiceGuidance):
    """VoiceGuidance subclass backed by FakeEngine (no audio hardware needed)."""

    def __init__(self) -> None:
        self.fake_engine = FakeEngine(duration=0.0)
        cfg = SpeechConfig(
            cooldown_s=config.REPEAT_COOLDOWN_S,
            adapter_options=AdapterOptions(
                frame_width=config.INPUT_WIDTH,
                labels=config.TARGET_CLASSES,
                label_priorities=config.TTS_LABEL_PRIORITIES,
            ),
        )
        cfg.ttl_by_kind[KIND_OBJECT] = config.TTS_OBJECT_TTL_S
        super().__init__(speech_config=cfg)

    def start(self) -> "_FakeEngineVoice":
        if self._manager is None:
            self._manager = SpeechManager(self.fake_engine, self._speech_config)
        return self


class TestPipelineIntegration(unittest.TestCase):
    def test_fake_detector_demo_scenario_end_to_end(self):
        persistence = PersistenceFilter()
        voice = _FakeEngineVoice().start()
        try:
            ticks = list(FakeDetector(DEMO_SCENARIO, DEMO_LENGTH_S).run(realtime=False))

            def paced_ticks():
                waited_before_loss = False
                for tick in ticks:
                    if tick.camera_status == "lost" and not waited_before_loss:
                        # Let background SpeechManager process pre-loss detections before
                        # instant fast-mode ticks jump straight to camera loss.
                        voice.manager.wait_until_idle(2.0)
                        waited_before_loss = True
                    yield tick

            run_tick_stream(paced_ticks(), voice, persistence, fast=True)
            self.assertTrue(voice.manager.wait_until_idle(5.0))
            spoken = list(voice.fake_engine.spoken)
        finally:
            voice.stop()

        loss_notice = "Camera disconnected. Object announcements stopped."
        restored_notice = "Camera reconnected."
        self.assertEqual(spoken.count(loss_notice), 1)
        self.assertEqual(spoken.count(restored_notice), 1)

        loss_idx = spoken.index(loss_notice)
        before_loss = spoken[:loss_idx]
        after_loss = spoken[loss_idx + 1:]

        self.assertIn(restored_notice, after_loss)
        self.assertTrue(before_loss, "Expected object announcement before camera loss")
        self.assertTrue(
            any(msg.lower().startswith("backpack") for msg in after_loss),
            f"Expected post-recovery backpack message, got {after_loss}",
        )

        for msg in spoken:
            low = msg.lower()
            self.assertNotIn("near", low)
            self.assertNotIn("close", low)
            self.assertIsNone(re.search(r"\d+\s*m\b", low), f"Unexpected distance claim in {msg!r}")
            if msg not in (loss_notice, restored_notice):
                self.assertTrue(
                    any(low.startswith(cls) for cls in ALLOWED_PREFIXES),
                    f"Unexpected class spoken: {msg!r}",
                )


if __name__ == "__main__":
    unittest.main()
