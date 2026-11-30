import re
import unittest

from main import run_tick_stream
from modules.tts import AdapterOptions, FakeEngine, KIND_OBJECT, SpeechConfig, SpeechManager
from modules.voice_guidance import VoiceGuidance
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
            run_tick_stream(ticks, voice, persistence, fast=True)
            self.assertTrue(voice.manager.wait_until_idle(5.0))
            spoken = list(voice.fake_engine.spoken)
        finally:
            voice.stop()

        loss_notice = "Camera disconnected. Object announcements stopped."
        self.assertEqual(spoken.count(loss_notice), 1)

        loss_idx = spoken.index(loss_notice)
        before_loss = spoken[:loss_idx]
        after_loss = spoken[loss_idx + 1:]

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
            if msg != loss_notice:
                self.assertTrue(
                    any(low.startswith(cls) for cls in ALLOWED_PREFIXES),
                    f"Unexpected class spoken: {msg!r}",
                )


if __name__ == "__main__":
    unittest.main()
