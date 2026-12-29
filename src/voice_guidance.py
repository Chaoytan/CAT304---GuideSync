"""Module 3 - voice guidance facade over ``src.tts``.

Provides ``VoiceGuidance`` backed by ``SpeechManager`` (priority queue,
cooldown suppression, object staleness filtering, repeat/summary requests, and
interruptible pyttsx3 speech). Speech results can be written to a CSV while running.
"""
from __future__ import annotations

import csv
import math
import time
from typing import Any, Callable

from src import config
from src.distance import object_distance
from src.tts import (
    AdapterOptions,
    KIND_OBJECT,
    KIND_ROUTE,
    KIND_USER,
    Message,
    Priority,
    ConsoleEngine,
    Pyttsx3Engine,
    SpeechConfig,
    SpeechEngine,
    SpeechManager,
)


class PrintBackend:
    """Fallback backend that prints spoken text (also used by --no-voice and tests)."""

    def __init__(self) -> None:
        self.spoken: list[str] = []

    def say(self, text: str) -> None:
        self.spoken.append(text)
        print(f"[voice] {text}")


class _BackendEngine(SpeechEngine):
    """Adapt a simple ``say(text)`` backend factory to ``SpeechEngine``."""

    def __init__(self, backend_factory: Callable[[], Any], min_gap: float = 0.0) -> None:
        super().__init__()
        self._backend_factory = backend_factory
        self._backend: Any = None
        self._min_gap = min_gap
        self._last_end = 0.0

    def speak(self, text: str, on_start: Callable[[], None] | None = None) -> bool:
        if self.interrupted:
            return False
        if self._backend is None:
            self._backend = self._backend_factory()
        wait = self._min_gap - (time.monotonic() - self._last_end)
        if wait > 0:
            end = time.monotonic() + wait
            while time.monotonic() < end:
                if self.interrupted:
                    return False
                time.sleep(0.01)
        if on_start:
            on_start()
        self._backend.say(text)
        self._last_end = time.monotonic()
        return not self.interrupted


def is_speech_result(entry: dict[str, Any]) -> bool:
    """Return True for ``SpeechManager`` events worth saving.

    Messages held back by the cooldown, muting or a newer copy are left out:
    that happens on almost every frame.
    """
    held_back = entry["event"] == "dropped" and entry["reason"] in {"cooldown", "duplicate_active", "replaced", "paused"}
    return entry["event"] != "submitted" and not held_back


class SpeechLog:
    """Writes each speech result to a CSV as it happens, so a long run or a crash loses nothing."""

    COLUMNS = ("time", "event", "reason", "kind", "priority", "latency_s", "text")

    def __init__(self, path: str) -> None:
        self._file = open(path, "w", newline="", encoding="utf-8", buffering=1)  # written line by line
        self._rows = csv.writer(self._file)
        self._rows.writerow(self.COLUMNS)

    def write(self, entry: dict[str, Any]) -> None:
        """Write one speech result."""
        latency = entry.get("latency_s")
        self._rows.writerow([
            f"{time.time():.3f}", entry["event"], entry["reason"], entry.get("kind", ""), entry.get("priority", ""),
            "" if latency is None else f"{latency:.3f}", entry.get("text", ""),
        ])

    def close(self) -> None:
        self._file.close()


class VoiceGuidance:
    """Thread-safe voice output controller integrating ``SpeechManager``."""

    def __init__(
        self,
        backend_factory: Callable[[], Any] | None = None,
        min_gap: float | None = None,
        speech_config: SpeechConfig | None = None,
        say_distance: bool = False,
        log_path: str | None = None,
        on_result: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self._backend_factory = backend_factory
        self._min_gap = config.MIN_GAP_BETWEEN_SPEECH_S if min_gap is None else min_gap
        if speech_config is None:
            speech_config = SpeechConfig(
                cooldown_s=config.REPEAT_COOLDOWN_S,
                adapter_options=AdapterOptions(
                    frame_width=config.INPUT_WIDTH,
                    labels=config.TARGET_CLASSES,
                    label_priorities=config.TTS_LABEL_PRIORITIES,
                    distance=object_distance if say_distance else None,
                ),
            )
            speech_config.ttl_by_kind[KIND_OBJECT] = config.TTS_OBJECT_TTL_S
        self._speech_config = speech_config
        self._manager: SpeechManager | None = None
        self._muted = False
        self._summary: Message | None = None  # shown in the pop-up; None = closed
        self._summary_until = 0.0
        self._muted_notice: Message | None = None
        self._log_path = log_path
        self._log: SpeechLog | None = None
        self._on_result = on_result  # also receives each speech result; it must not wait
        self._no_audio = False  # True when speech is only printed because the voice did not start

    def _build_engine(self) -> SpeechEngine:
        if self._backend_factory is not None:
            return _BackendEngine(self._backend_factory, self._min_gap)
        try:
            eng = Pyttsx3Engine(rate=config.SPEECH_RATE, voice=config.SPEECH_VOICE, keep_awake=True)
            eng.check()
            return eng
        except Exception as exc:  # missing package, no audio device, ...
            print(f"[voice] pyttsx3 unavailable ({exc}); printing instead")
            self._no_audio = True
            return ConsoleEngine()

    @property
    def manager(self) -> SpeechManager:
        """Return the active ``SpeechManager``, starting it lazily if needed."""
        if self._manager is None:
            self.start()
        assert self._manager is not None
        return self._manager

    # --- lifecycle ----------------------------------------------------------
    def start(self) -> "VoiceGuidance":
        if self._manager is None:
            if self._log_path is not None:
                self._log = SpeechLog(self._log_path)
            self._manager = SpeechManager(self._build_engine(), self._speech_config, on_event=self._save_event)
            if self._muted:
                self._manager.pause()
        return self

    def _save_event(self, entry: dict[str, Any]) -> None:
        if is_speech_result(entry):
            if self._on_result is not None:
                self._on_result(entry)
            if self._log is not None:
                self._log.write(entry)

    def stop(self) -> None:
        if self._manager is not None:
            self._manager.close()
            self._manager = None
        if self._log is not None:
            self._log.close()
            self._log = self._log_path = None  # starting again must not overwrite this file

    def __enter__(self) -> "VoiceGuidance":
        return self.start()

    def __exit__(self, *exc: Any) -> None:
        self.stop()

    # --- controls -----------------------------------------------------------
    def mute(self) -> None:
        self._muted = True
        if self._manager is not None:
            self._manager.pause()
            if self._summary is not None:
                self._manager.cancel(self._summary)  # the pop-up stays open

    def unmute(self) -> None:
        self._muted = False
        if self._manager is not None:
            if self._muted_notice is not None:
                self._manager.cancel(self._muted_notice)  # no longer true
            self._manager.resume()

    @property
    def muted(self) -> bool:
        return self._manager.paused if self._manager is not None else self._muted

    @property
    def failed(self) -> bool:
        """True while the wearer hears nothing: the voice did not start, or the last sentence failed."""
        return self._no_audio or (self._manager is not None and self._manager.engine_failures > 0)

    # --- speaking -----------------------------------------------------------
    def speak(self, decision: Any, **kwargs: Any) -> None:
        """Submit text, obstacle decisions, checkpoint events, or system notices.

        Muting is left to ``SpeechManager``: it rejects routine speech while paused
        but still lets critical notices (e.g. camera lost) through.
        """
        if decision is None:
            return
        self.manager.submit(decision, **kwargs)

    def answer_route(self, event: dict[str, Any]) -> None:
        """Say the instruction after a confirm or a branch choice, in place of the old cue."""
        self.manager.cancel_pending([KIND_ROUTE], reason="answered")
        self.speak(event)

    def feedback(self, text: str) -> Message:
        """Answer a phone press. Heard while muted, and "repeat" does not say it again."""
        message = Message(
            text=text, priority=Priority.USER_REQUEST, kind=KIND_USER,
            bypass_cooldown=True, meta={"repeatable": False},
        )
        self.manager.submit(message)
        return message

    def say_muted(self) -> None:
        """Tell the wearer why nothing happens. Quick presses do not pile up."""
        if self._muted_notice is None or not self.manager.is_active(self._muted_notice):
            self._muted_notice = self.feedback("You are muted. Unmute to continue.")

    def repeat(self) -> None:
        """Repeat the last spoken message, or say that the voice is muted."""
        if self.muted:
            self.say_muted()
        else:
            self.manager.repeat_last()

    def summary(self) -> None:
        """Speak a brief summary of recently seen objects."""
        if self.muted:
            self._summary = self.manager.summary_message()  # shown on the dashboard only
        else:
            self._summary = self.manager.request_summary().message
        self._summary_until = time.monotonic() + config.SUMMARY_POPUP_S

    def summary_popup(self) -> tuple[str, list[tuple[str, str]]] | None:
        """Return the summary text and the recent messages while the pop-up should be open."""
        if self._summary is None:
            return None
        now = time.monotonic()
        # Compare the message itself: a normal announcement can have the same text.
        if self.manager.is_active(self._summary):
            self._summary_until = now + config.SUMMARY_POPUP_S  # count from the end of the speech
        if now >= self._summary_until:
            self._summary = None
            return None
        return self._summary.text, self.manager.recent_speech()

    def close_summary(self) -> None:
        """Close the summary pop-up and stop speaking the summary."""
        if self._summary is not None:
            self.manager.cancel(self._summary)
            self._summary = None

    def cancel_objects(self, reason: str = "camera_lost") -> int:
        """Drop queued object announcements (e.g. on camera loss)."""
        if self._manager is None:
            return 0
        return self._manager.cancel_pending([KIND_OBJECT], interrupt_current=False, reason=reason)

    def object_cooldowns(self) -> list[tuple[str, int]]:
        """Return (object, whole seconds left) for objects that are not repeated yet, for the dashboard."""
        return sorted(
            (key.removeprefix("obj:"), math.ceil(seconds))
            for key, seconds in self.manager.cooldowns().items()
            if key.startswith("obj:")
        )

    def stats(self) -> dict[str, Any]:
        """Return SpeechManager statistics."""
        return self.manager.stats()

    def export_log(self, path: str) -> None:
        """Export SpeechManager event logs to CSV or JSON."""
        self.manager.export_log(path)


if __name__ == "__main__":
    with VoiceGuidance() as voice:
        for msg in ["Person, centre of view.", "Chair, left of view.", "Bottle, right of view."]:
            voice.speak(msg)
            time.sleep(3)
