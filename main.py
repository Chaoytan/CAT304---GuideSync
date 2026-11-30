"""GuideSync - run the pipeline: capture -> YOLO11n -> persistence/route -> TTS.

Only YOLO11n is machine learning; persistence filtering, priority rules,
ArUco checkpoint matching (classical CV), and speech selection are rule-based.

Examples:
    $env:CAM_INDEX = "1"
    python main.py                                  # live camera (YOLO11n)
    python main.py --source "http://...:8080/video" # IP camera or video file
    python main.py --fake --no-voice                # FakeDetector demo scenario
    python main.py --route basic                    # include ArUco checkpoint guidance

Keys in the preview window (debug view for the team; wearer hears speech only):
    q = quit, m = mute/unmute voice, v = repeat last, s = scene summary
    (with --route): c = confirm checkpoint, l/r = branch choice, x = reset route
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from typing import Optional

import cv2

from src import config
from src.capture import Camera, Frame, camera_index_from_env
from src.detection import Detector, PersistenceFilter
from src.fake_detector import DEMO_LENGTH_S, DEMO_SCENARIO, FakeDetector
from modules.direction_checkpoint import MarkerReader, Route
from modules.lounge import LoungeRoute
from modules.tts import AdapterOptions, SpeechConfig
from modules.voice_guidance import PrintBackend, VoiceGuidance
from ui import dashboard


class _SourceCapture:
    """Video/IP-stream adapter matching Camera's start/get_latest/status/stop surface."""

    def __init__(self, source: str) -> None:
        self._source = int(source) if source.isdigit() else source
        self._cap: Optional[cv2.VideoCapture] = None
        self._frame_id = 0
        self.status = "stopped"

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self._source)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self._source!r}")
        self.status = "ok"

    def get_latest(self) -> Optional[Frame]:
        if self._cap is None:
            return None
        ok, image = self._cap.read()
        if not ok or image is None:
            self.status = "lost"
            return None
        frame = Frame(self._frame_id, time.monotonic(), image)
        self._frame_id += 1
        self.status = "ok"
        return frame

    def stop(self) -> None:
        self.status = "stopped"
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="GuideSync navigation assistant")
    p.add_argument("--source", default=None, help="camera index, IP stream URL, or video path")
    p.add_argument("--fake", action="store_true", help="use FakeDetector demo scenario instead of camera/YOLO")
    p.add_argument("--fast", action="store_true", help="with --fake, run without real-time frame pacing")
    p.add_argument("--device", default=config.DEVICE, help="YOLO device: 'auto', 'cpu', or '0'")
    p.add_argument("--no-voice", action="store_true", help="print messages instead of speaking")
    p.add_argument("--no-ui", action="store_true", help="do not open the team debug window")
    p.add_argument(
        "--route",
        default="none",
        choices=("none", "basic", "lounge"),
        help="enable Module 2 ArUco checkpoint route guidance",
    )
    return p.parse_args()


def _init_route(route_mode: str):
    if route_mode == "lounge":
        route = LoungeRoute()
        return route, MarkerReader(route.dictionary_name)
    if route_mode == "basic":
        return Route(), MarkerReader()
    return None, None


def _warm_up(source_cam, detector: Detector, timeout_s: float = 10.0) -> Frame:
    """Wait for the first frame and warm up YOLO11n before timing anything."""
    start = time.monotonic()
    first = source_cam.get_latest()
    while first is None:
        if time.monotonic() - start > timeout_s:
            raise RuntimeError("No frame from camera during warm-up")
        time.sleep(0.01)
        first = source_cam.get_latest()
    detector.detect(first)
    return first


def _handle_key(key: int, voice: VoiceGuidance, route, checkpoint: dict | None, route_mode: str) -> bool:
    """Process one OpenCV key press; return False to exit the loop."""
    if key == ord("q"):
        return False
    if key == ord("m"):
        voice.unmute() if voice.muted else voice.mute()
    elif key == ord("v"):
        voice.repeat()
    elif key == ord("s"):
        voice.summary()
    elif route is not None:
        if key == ord("x"):
            route.reset()
        elif key == ord("c") and checkpoint is not None:
            route.confirm(checkpoint.get("expected"))
        elif route_mode == "lounge" and key in (ord("l"), ord("r")):
            selection = route.choose("left" if key == ord("l") else "right")
            if selection:
                voice.speak(selection)
    return True


def _build_voice(no_voice: bool) -> VoiceGuidance:
    speech_cfg = SpeechConfig(
        cooldown_s=config.REPEAT_COOLDOWN_S,
        adapter_options=AdapterOptions(frame_width=config.INPUT_WIDTH),
    )
    speech_cfg.ttl_by_kind["object"] = config.TTS_OBJECT_TTL_S
    return VoiceGuidance(
        backend_factory=PrintBackend if no_voice else None,
        speech_config=speech_cfg,
    ).start()


def _run_fake(args: argparse.Namespace, voice: VoiceGuidance, persistence: PersistenceFilter, log) -> None:
    fake = FakeDetector(DEMO_SCENARIO, DEMO_LENGTH_S)
    for tick in fake.run(realtime=not args.fast):
        t0 = time.perf_counter()
        if tick.camera_status != "ok":
            voice.cancel_objects("camera_lost")
            voice.speak({"type": "system", "event": "camera_lost"})
            continue
        accepted = persistence.update(tick.detections)
        if accepted:
            voice.speak(accepted, created_at=time.monotonic() if args.fast else None)
        dt = time.perf_counter() - t0
        log.writerow([
            f"{time.time():.3f}",
            f"{1 / dt:.1f}" if dt > 0 else "0.0",
            f"{dt * 1000:.0f}",
            len(accepted),
            ", ".join(d.class_name for d in accepted),
            "",
        ])


def main() -> None:
    args = parse_args()
    route, reader = _init_route(args.route)
    persistence = PersistenceFilter()
    voice = _build_voice(args.no_voice)

    os.makedirs(config.LOG_DIR, exist_ok=True)
    log_path = os.path.join(config.LOG_DIR, f"run_{datetime.now():%Y%m%d_%H%M%S}.csv")

    cam = None
    try:
        with open(log_path, "w", newline="", encoding="utf-8") as log_file:
            log = csv.writer(log_file)
            log.writerow(["time", "fps", "latency_ms", "n_detections", "message", "checkpoint_status"])

            if args.fake:
                print("Running FakeDetector demo scenario. Press Ctrl+C to stop.")
                _run_fake(args, voice, persistence, log)
                voice.manager.wait_until_idle(5.0)
                return

            detector = Detector(device=args.device)
            cam = _SourceCapture(args.source) if args.source is not None else Camera(camera_index_from_env())
            cam.start()
            _warm_up(cam, detector)

            fps, last_id = 0.0, -1
            print("Running. Press q in the window (or Ctrl+C) to stop.")
            while True:
                frame = cam.get_latest()
                if frame is None or cam.status != "ok":
                    print("Video source ended or camera lost.")
                    voice.cancel_objects("camera_lost")
                    voice.speak({"type": "system", "event": "camera_lost"})
                    voice.manager.wait_until_idle(3.0)
                    if route is not None:
                        route.reset()
                    break
                if frame.frame_id == last_id:
                    time.sleep(0.005)
                    continue
                last_id = frame.frame_id

                t0 = time.perf_counter()
                checkpoint = route.observe(reader.read(frame.image)) if route is not None and reader is not None else None
                if checkpoint and checkpoint.get("text"):
                    voice.speak(checkpoint, created_at=frame.timestamp)

                detections = detector.detect(frame)
                accepted = persistence.update(detections)
                if accepted:
                    voice.speak(accepted)

                dt = time.perf_counter() - t0
                fps = 0.9 * fps + 0.1 * (1 / dt) if fps else 1 / dt
                spoken_text = (
                    checkpoint["text"]
                    if checkpoint and checkpoint.get("text")
                    else ", ".join(f"{d.class_name} ({d.zone})" for d in accepted)
                )
                log.writerow([
                    f"{time.time():.3f}",
                    f"{fps:.1f}",
                    f"{dt * 1000:.0f}",
                    len(accepted),
                    spoken_text,
                    checkpoint["status"] if checkpoint else "",
                ])

                if not args.no_ui:
                    view = dashboard.draw(
                        frame.image,
                        accepted,
                        None,
                        fps,
                        dt * 1000,
                        voice.muted,
                        checkpoint=checkpoint,
                    )
                    cv2.imshow("GuideSync", view)
                    key = cv2.waitKey(1) & 0xFF
                    if not _handle_key(key, voice, route, checkpoint, args.route):
                        break
    except KeyboardInterrupt:
        pass
    finally:
        if cam is not None:
            cam.stop()
        voice.stop()
        cv2.destroyAllWindows()
        print(f"Log saved to {log_path}")


if __name__ == "__main__":
    main()
