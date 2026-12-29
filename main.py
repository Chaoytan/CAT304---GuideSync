"""GuideSync - run the pipeline: capture -> YOLO11n -> persistence/route -> TTS.

Only YOLO11n is machine learning; persistence filtering, priority rules,
ArUco checkpoint matching (classical CV), and speech selection are rule-based.

Examples:
    $env:CAM_INDEX = "0"                            # only if the camera is not index 1
    python main.py                                  # live camera (YOLO11n)
    python main.py --source "http://...:8080/video" # IP camera or video file
    python main.py --fake --no-voice                # FakeDetector demo scenario
    python main.py --route basic                    # include ArUco checkpoint guidance
    python main.py --route lounge --distance --phone  # marker and object distance, phone remote

Keys in the preview window (debug view for the team; wearer hears speech only):
    q = quit, m = mute/unmute voice, v = repeat last, s = scene summary (again to close),
    a = session analysis (again to close), f = full screen on/off
    (with --route): c = confirm checkpoint, l/e/r = left/centre/right at a junction, x = reset route
"""
from __future__ import annotations

import argparse
import csv
import os
import sqlite3
import threading
import time
from datetime import datetime
from typing import Iterable, Optional

import cv2

from src import config
from src.capture import Camera, Frame, camera_index_from_env
from src.detection import Detector, PersistenceFilter
from src.distance import MarkerDistance, mark_too_far, object_distance
from src.fake_detector import DEMO_LENGTH_S, DEMO_SCENARIO, FakeDetector, Tick
from src import dashboard
from src.navigation.auto_confirm import AutoConfirm
from src.navigation.direction_checkpoint import MarkerReader, Route
from src.navigation.lounge import LoungeRoute
from src.obstacle_analyzer import prioritize
from src.phone_remote import PhoneRemote
from src.route_store import BUILT_IN, DICTIONARY, RouteStore
from src.session_store import NO_SESSION, SessionStore
from src.tts import KIND_SYSTEM
from src.voice_guidance import PrintBackend, VoiceGuidance


class _SourceCapture:
    """Video file, webcam or IP stream with Camera's start/get_latest/status/stop surface.

    A video file is read frame by frame. A webcam or stream is read in a background
    thread that keeps only the newest frame, so slow detection never leaves the
    picture and the speech behind on old frames.
    """

    def __init__(self, source: str) -> None:
        self._source = int(source) if source.isdigit() else source
        self._is_file = isinstance(self._source, str) and os.path.exists(self._source)
        self._cap: Optional[cv2.VideoCapture] = None
        self._latest: Optional[Frame] = None
        self._next_id = 0
        self._last_frame_time = 0.0
        self._failed = False
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self.ended = False

    def _open(self) -> cv2.VideoCapture:
        """Open the source; ask a camera for the best picture, because OpenCV defaults to 640x480."""
        cap = cv2.VideoCapture(self._source)
        if isinstance(self._source, int) and cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            # The camera uses its nearest size, e.g. 1280x720 for many built-in webcams.
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
        return cap

    def start(self) -> None:
        self._cap = self._open()
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self._source!r}")
        self._last_frame_time = time.monotonic()
        self._running = True
        if not self._is_file:
            self._thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._thread.start()

    def _read(self) -> bool:
        """Read one frame into ``_latest``; return False if the source gave none."""
        ok, image = self._cap.read()
        self._failed = not ok or image is None
        if self._failed:
            return False
        self._latest = Frame(self._next_id, time.monotonic(), image)
        self._last_frame_time = self._latest.timestamp
        self._next_id += 1
        return True

    def _reader_loop(self) -> None:
        """Keep the newest frame of a live source, and reopen the source when it is lost."""
        while self._running:
            if not self._read():
                self._cap.release()
                time.sleep(config.CAMERA_REOPEN_INTERVAL_S)
                if self._running:
                    self._cap = self._open()
        self._cap.release()

    @property
    def status(self) -> str:
        """Return "ok", "lost" or "stopped"."""
        if not self._running:
            return "stopped"
        stalled = not self._is_file and time.monotonic() - self._last_frame_time > config.CAMERA_LOSS_TIMEOUT_S
        return "lost" if self._failed or stalled else "ok"

    def get_latest(self) -> Optional[Frame]:
        """Return the newest live frame, or the next frame of a video file."""
        if self._is_file:
            if self.ended or not self._running:
                return None
            if not self._read():
                self.ended = True
                return None
        return self._latest

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)  # the thread releases the source itself
            self._thread = None
        elif self._cap is not None:
            self._cap.release()


class _FpsMeter:
    """Frames handled per second, from the time between frames, so drawing and waiting count too."""

    def __init__(self) -> None:
        self._last: float | None = None
        self._interval = 0.0

    @property
    def fps(self) -> float:
        """Return the smoothed rate, or 0 while it is not known yet."""
        return 1 / self._interval if self._interval else 0.0

    def tick(self, now: float) -> None:
        """Count one handled frame."""
        if self._last is not None and now > self._last:
            gap = now - self._last
            self._interval = 0.9 * self._interval + 0.1 * gap if self._interval else gap
        self._last = now

    def reset(self) -> None:
        """Start again after a camera loss, so that the pause is not counted."""
        self._last, self._interval = None, 0.0


WINDOW_NAME = "GuideSync"
PHONE_WINDOW_NAME = "Scan with the phone"
CENTRE_TAP_S = 5.0  # a second tap within this time chooses the centre path at a junction
PHONE_KEYS = {"confirm": "c", "left": "l", "right": "r", "repeat": "v", "mute": "m"}
IDLE_REDRAW_S = 0.1  # redraw this often while waiting for a new frame


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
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
        help="ArUco checkpoint route: none, basic, lounge, or the name of a route made in app.py",
    )
    p.add_argument("--distance", action="store_true",
                   help="say the approximate distance to markers, and a rough estimate for objects")
    p.add_argument("--marker-cm", type=float, default=config.MARKER_SIZE_M * 100,
                   help="measured side of the printed black square, in cm (default: %(default)g)")
    p.add_argument("--phone", action="store_true", help="let a phone on the same Wi-Fi press the main buttons")
    p.add_argument("--tester", default="", help="code of the person testing, e.g. P1, saved with the results (not a name)")
    args = p.parse_args(argv)
    if args.fake and (args.distance or args.phone):
        p.error("--distance and --phone need the camera, so they cannot be used with --fake")
    try:
        if args.route not in BUILT_IN and args.route not in RouteStore().routes():
            p.error(f"there is no route called {args.route!r}")
    except sqlite3.Error as exc:
        p.error(f"the saved routes cannot be read: {exc}")
    if args.marker_cm <= 0:
        p.error("--marker-cm must be more than 0")
    return args


def _init_route(route: str):
    """Return the chosen route, its marker reader, and the mode that decides which keys and buttons it has."""
    if route == "none":
        return None, None, "none"
    try:
        store = RouteStore()
        chosen, mode = store.guidance(route), store.mode(route)
    except sqlite3.Error as exc:
        if route not in BUILT_IN:
            raise
        print(f"The saved routes cannot be read, so the original {route} route is used: {exc}")
        chosen, mode = LoungeRoute() if route == "lounge" else Route(), route
    return chosen, MarkerReader() if isinstance(chosen, Route) else MarkerReader(DICTIONARY), mode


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


def _handle_key(key: int, voice: VoiceGuidance, route, checkpoint: dict | None, route_mode: str,
                session: SessionStore = NO_SESSION) -> tuple[bool, dict | None]:
    """Process one OpenCV key press; return (keep_running, updated_checkpoint)."""
    if key == ord("q"):
        return False, checkpoint
    if key == ord("m"):
        voice.unmute() if voice.muted else voice.mute()
        session.event("muted" if voice.muted else "unmuted")
    elif key == ord("v"):
        voice.repeat()
    elif key == ord("s"):
        if voice.summary_popup() is None:
            voice.summary()
        else:
            voice.close_summary()
    elif key == ord("a"):
        session.toggle_analysis()
    elif key == ord("f"):
        dashboard.toggle_full_screen(WINDOW_NAME)
    elif route is not None:
        if key == ord("x"):
            route.reset()
            session.event("route_reset")
            return True, None
        choice_keys = {ord(letter): side for side, letter in dashboard.CHOICE_KEYS.items()}
        wants_progress = key == ord("c") or (route_mode == "lounge" and key in choice_keys)
        if wants_progress and voice.muted:
            voice.say_muted()  # the route must not move on without the wearer hearing the instruction
        elif wants_progress and checkpoint is not None and checkpoint.get("too_far"):
            session.event("too_far")  # "turn right here" would be said too early; the dashboard says "move closer"
        elif key == ord("c") and checkpoint is not None:
            if route.confirm(checkpoint.get("expected")):
                voice.answer_route(route.confirmation)  # the instruction for this checkpoint
                session.checkpoint(_stop_name(route, route.confirmation["name"]), route.progress())
                return True, None  # its cue is used up; wait for the next camera frame
        elif route_mode == "lounge" and key in choice_keys:
            selection = route.choose(choice_keys[key])
            if selection:
                voice.answer_route(selection)
                wrong_turn = selection["wrong_turn"] if "wrong_turn" in selection else route.state == "dead_end"
                session.checkpoint(selection.get("stop") or _stop_name(route, "choice"), route.progress(),
                                   choice=selection["name"], wrong_turn=wrong_turn)
                return True, selection
    return True, checkpoint


def _stop_name(route, name: str) -> str:
    """Return a checkpoint name for people; the lounge route uses short state names inside."""
    return getattr(route, "names", {}).get(name, name)


def _handle_phone(phone: PhoneRemote, voice: VoiceGuidance, route, checkpoint: dict | None, route_mode: str,
                  session: SessionStore = NO_SESSION) -> dict | None:
    """Treat waiting phone presses like key presses, and tell the wearer what happened.

    The wearer cannot see the dashboard, so every press gets a spoken answer.
    While muted, nothing but unmuting is done: the route must not move on
    without the wearer hearing the next instruction.
    """
    while (button := phone.next_press()) is not None:
        if voice.muted and button != "mute":
            voice.say_muted()
            continue
        if button in ("confirm", "left", "right") and checkpoint is not None and checkpoint.get("too_far"):
            voice.feedback("Move closer. The marker is too far away.")
            session.event("too_far")
            continue
        before = route.progress() if route is not None else None
        status = checkpoint.get("status") if checkpoint else None
        letter = PHONE_KEYS[button]
        if button == "confirm" and status == "choice_visible" and "centre" in dashboard.choices(checkpoint):
            # The phone has no centre button. Two taps, so that a tap out of habit does not choose a path.
            now = time.monotonic()
            if route.centre_tap_at is None or now - route.centre_tap_at > CENTRE_TAP_S:
                route.centre_tap_at = now
                voice.feedback("Tap again for centre.")
                continue
            letter = dashboard.CHOICE_KEYS["centre"]
        _, updated = _handle_key(ord(letter), voice, route, checkpoint, route_mode, session)
        if button == "mute":
            voice.feedback("Voice muted." if voice.muted else "Voice on.")
        elif button == "confirm":
            if route.progress() != before:
                pass  # the route has answered with "Confirmed." and the instruction
            elif status == "complete":
                voice.feedback("The route is already complete.")
            elif status == "choice_visible":
                voice.feedback("Choose left or right.")
            else:
                voice.feedback("Cannot confirm yet. The checkpoint marker is not in view.")
        elif button in ("left", "right"):
            if updated is checkpoint and status == "choice_visible":
                voice.feedback(f"There is no {button} path here.")
            elif updated is checkpoint:
                voice.feedback("Cannot choose now. The junction markers are not in view.")
        checkpoint = updated
    return checkpoint


def _start_phone(route_mode: str, screen) -> PhoneRemote | None:
    """Start the phone page and show its address; the program still works without it."""
    try:
        phone = PhoneRemote(route_mode).start()
    except OSError as exc:
        print(f"Phone remote not started (port {config.PHONE_PORT}): {exc}")
        return None
    print(f"Phone remote: open {phone.url} on a phone on the same Wi-Fi.")
    print("  Tap = confirm, swipe left/right = choose, tap twice = centre, up = repeat, down = mute. For a screen reader add /buttons.")
    if screen is not None:
        screen.show_phone(phone)
    return phone


def _build_voice(no_voice: bool, say_distance: bool = False, log_path: str | None = None, on_result=None) -> VoiceGuidance:
    return VoiceGuidance(backend_factory=PrintBackend if no_voice else None, say_distance=say_distance,
                         log_path=log_path, on_result=on_result).start()


def _start_session(args: argparse.Namespace, route) -> SessionStore:
    """Start saving this run; video files and the fake demo are marked, so they do not count in the averages."""
    is_file = args.source is not None and os.path.isfile(args.source)
    options = {k: v for k, v in vars(args).items() if k != "source"}  # a camera address can contain a password
    return SessionStore(
        os.path.join(config.LOG_DIR, config.SESSION_DB_NAME),
        route=args.route,
        source="fake" if args.fake else "video" if is_file else "live",
        tester=args.tester,
        checkpoints_total=len(route.progress()) if route is not None else 0,
        settings={**config.snapshot(), "options": options, "route_steps": getattr(route, "steps", None)},
    )


def _describe(detection, say_distance: bool) -> str:
    """Return one detection for the log, e.g. "chair (centre)" or "chair (centre, about 2 metres)"."""
    distance = object_distance(detection.class_name, detection.box_xyxy) if say_distance else None
    return f"{detection.class_name} ({detection.zone}{', ' + distance[1] if distance else ''})"


def view_state(fps: float, latency_ms: float, voice: VoiceGuidance, checkpoint, status: str, route, route_mode: str,
               say_distance: bool = False, session: SessionStore = NO_SESSION) -> dict:
    """Return everything the operator sees besides the camera picture and the boxes."""
    message, speaking = voice.manager.latest_speech
    return dict(
        fps=fps,
        latency_ms=latency_ms,
        muted=voice.muted,
        voice_failed=voice.failed,
        checkpoint=checkpoint,
        camera_status=status,
        message=message,
        speaking=speaking,
        cooldowns=voice.object_cooldowns(),
        summary=voice.summary_popup(),
        route_mode=route_mode,
        progress=route.progress() if route is not None else (),
        distance=object_distance if say_distance else None,
        analysis=(session.analysis() or ()) if session.analysis_open else None,
        not_saved=session.failed,
    )


class OpenCvScreen:
    """The simple window of main.py. app.py gives run() another screen with the same methods."""

    def open(self) -> None:
        dashboard.open_window(WINDOW_NAME)

    def show_phone(self, phone: PhoneRemote) -> None:
        """Show the phone address as a QR code."""
        cv2.imshow(PHONE_WINDOW_NAME, phone.qr_picture())
        cv2.setWindowProperty(PHONE_WINDOW_NAME, cv2.WND_PROP_TOPMOST, 1)

    def show(self, frame: Frame, accepted, voice: VoiceGuidance, session: SessionStore, state: dict) -> int:
        """Show one frame; return the pressed key, or 255."""
        dashboard.show(WINDOW_NAME, dashboard.draw(frame.image, accepted, **state))
        return self.poll()

    def poll(self) -> int:
        """Return the pressed key, or 255, without drawing."""
        return cv2.waitKey(1) & 0xFF

    def close(self) -> None:
        cv2.destroyAllWindows()


def handle_camera_status(
    status: str,
    prev_status: str,
    voice: VoiceGuidance,
    route=None,
    persistence: PersistenceFilter | None = None,
) -> str:
    """Announce camera loss and recovery once each, and drop state from before the loss.

    Both notices skip the repeat cooldown and are heard while muted, so the last
    thing the wearer hears always matches the real camera state.
    """
    if status == "lost" and prev_status != "lost":
        voice.cancel_objects("camera_lost")
        # A "reconnected" notice still waiting to be spoken is no longer true.
        voice.manager.cancel_pending([KIND_SYSTEM], interrupt_current=False, reason="camera_lost")
        voice.speak({"type": "system", "event": "camera_lost", "bypass_cooldown": True})
        if persistence is not None:
            persistence.reset()
        if route is not None:
            # Keep confirmed progress; only withdraw the cue that was visible.
            route.observe([])
    elif status == "ok" and prev_status == "lost":
        voice.speak({
            "type": "system",
            "event": "camera_restored",
            "priority": "USER_REQUEST",  # lowest priority that is spoken while muted
            "bypass_cooldown": True,
        })
    return status


def announce_failure(voice: VoiceGuidance, timeout_s: float = 5.0) -> None:
    """Tell the wearer that detection has stopped before the program exits on an error.

    Every waiting message is dropped first, so no old notice or route instruction
    is spoken after "Object detection has stopped."
    """
    voice.manager.cancel_pending(interrupt_current=False, reason="detector_error")
    voice.speak({"type": "system", "event": "detector_error"})
    voice.manager.wait_until_idle(timeout_s)


def run_tick_stream(
    ticks: Iterable[Tick],
    voice: VoiceGuidance,
    persistence: PersistenceFilter,
    *,
    fast: bool = False,
    log=None,
) -> None:
    """Process a stream of FakeDetector ticks through persistence and VoiceGuidance."""
    prev_status = "ok"
    for tick in ticks:
        t0 = time.perf_counter()
        prev_status = handle_camera_status(tick.camera_status, prev_status, voice, persistence=persistence)
        if tick.camera_status != "ok":
            continue

        accepted = prioritize(persistence.update(tick.detections))
        if accepted:
            voice.speak(accepted, created_at=time.monotonic() if fast else None)

        if log is not None:
            dt = time.perf_counter() - t0
            log.writerow([
                f"{time.time():.3f}",
                "",  # no camera or detector here, so a speed would mean nothing
                f"{dt * 1000:.0f}",
                len(accepted),
                ", ".join(d.class_name for d in accepted),
                "",
            ])


def main() -> None:
    args = parse_args()
    run(args, None if args.no_ui else OpenCvScreen())


def run(args: argparse.Namespace, screen) -> int:
    """Guide until the operator quits or the video ends; return the session number (0 = not saved).

    `screen` shows the frames and returns the pressed keys, like OpenCvScreen; None = no window.
    """
    route, reader, mode = _init_route(args.route)
    marker_distance = MarkerDistance(args.marker_cm / 100)
    auto_confirm = AutoConfirm(config.AUTO_CONFIRM_S)
    persistence = PersistenceFilter()

    os.makedirs(config.LOG_DIR, exist_ok=True)
    started_at = f"{datetime.now():%Y%m%d_%H%M%S}"
    log_path = os.path.join(config.LOG_DIR, f"run_{started_at}.csv")
    speech_log_path = os.path.join(config.LOG_DIR, f"speech_{started_at}.csv")
    session = _start_session(args, route)
    voice = _build_voice(args.no_voice, args.distance, speech_log_path, session.speech)

    cam = None
    phone = None
    try:
        with open(log_path, "w", newline="", encoding="utf-8") as log_file:
            log = csv.writer(log_file)
            log.writerow(["time", "fps", "latency_ms", "n_detections", "message", "checkpoint_status"])

            if args.fake:
                print("Running FakeDetector demo scenario. Press Ctrl+C to stop.")
                fake = FakeDetector(DEMO_SCENARIO, DEMO_LENGTH_S)
                run_tick_stream(fake.run(realtime=not args.fast), voice, persistence, fast=args.fast, log=log)
                voice.manager.wait_until_idle(5.0)
                return session.id

            detector = Detector(device=args.device)
            cam = _SourceCapture(args.source) if args.source is not None else Camera(camera_index_from_env())
            cam.start()
            _warm_up(cam, detector)
            voice.speak({"type": "system", "event": "started"})

            speed, latency_ms, last_id, prev_status = _FpsMeter(), 0.0, -1, "ok"
            last_frame, last_shown = None, 0.0
            last_accepted = []
            last_checkpoint = None
            if screen is not None:
                screen.open()
            if args.phone:
                phone = _start_phone(mode, screen)
            print("Running. Press q in the window (or Ctrl+C) to stop.")
            while True:
                frame = cam.get_latest()
                if getattr(cam, "ended", False):
                    print("Video file ended.")
                    voice.manager.wait_until_idle(3.0)
                    break  # before the status check: the end of a file is not a lost camera
                status = cam.status
                if (status == "lost") != (prev_status == "lost"):
                    session.event("camera_lost" if status == "lost" else "camera_restored")
                prev_status = handle_camera_status(status, prev_status, voice, route, persistence)
                if status != "ok":
                    last_accepted = []
                    last_checkpoint = None
                    speed.reset()
                if last_checkpoint is None:
                    auto_confirm.reset()
                    marker_distance.reset()  # camera lost or route reset: say the full cue again
                if phone is not None:
                    last_checkpoint = _handle_phone(phone, voice, route, last_checkpoint, mode, session)

                if status != "ok" or frame is None or frame.frame_id == last_id:
                    if screen is not None and last_frame is not None:
                        if time.monotonic() - last_shown >= IDLE_REDRAW_S:
                            key = screen.show(last_frame, last_accepted, voice, session, view_state(
                                speed.fps, latency_ms, voice, last_checkpoint, status, route, mode, args.distance, session))
                            last_shown = time.monotonic()
                        else:
                            key = screen.poll()
                        keep_running, last_checkpoint = _handle_key(key, voice, route, last_checkpoint, mode, session)
                        if not keep_running:
                            break
                    time.sleep(0.02 if status != "ok" else 0.005)
                    continue

                last_id = frame.frame_id
                last_frame = frame
                t0 = time.perf_counter()

                checkpoint = route.observe(reader.read(frame.image)) if route is not None and reader is not None else None
                if checkpoint:
                    mark_too_far(checkpoint, reader.size_ratios, args.marker_cm / 100)
                if checkpoint and args.distance:
                    marker_distance.update(checkpoint, reader.size_ratios)
                if auto_confirm.update(checkpoint, voice.muted, time.monotonic()):
                    _handle_key(ord("c"), voice, route, checkpoint, mode, session)
                    checkpoint = route.confirmation  # already being spoken; shown and logged for this frame
                elif checkpoint and checkpoint.get("text") and not auto_confirm.counting:
                    # While counting, the instruction follows within a second, so the cue is left out.
                    voice.speak(checkpoint, created_at=frame.timestamp)
                last_checkpoint = checkpoint

                detections = detector.detect(frame)
                accepted = prioritize(persistence.update(detections))
                last_accepted = accepted
                if accepted:
                    voice.speak(accepted)

                speed.tick(time.perf_counter())
                latency_ms = (time.perf_counter() - t0) * 1000
                session.frame(latency_ms)
                spoken_text = (
                    checkpoint["text"]
                    if checkpoint and checkpoint.get("text")
                    else ", ".join(_describe(d, args.distance) for d in accepted)
                )
                log.writerow([
                    f"{time.time():.3f}",
                    f"{speed.fps:.1f}" if speed.fps else "",
                    f"{latency_ms:.0f}",
                    len(accepted),
                    spoken_text,
                    checkpoint["status"] if checkpoint else "",
                ])

                if screen is not None:
                    key = screen.show(frame, accepted, voice, session, view_state(
                        speed.fps, latency_ms, voice, checkpoint, status, route, mode, args.distance, session))
                    last_shown = time.monotonic()
                    keep_running, last_checkpoint = _handle_key(key, voice, route, checkpoint, mode, session)
                    if not keep_running:
                        break
    except KeyboardInterrupt:
        pass
    except Exception:
        announce_failure(voice)
        raise
    finally:
        if phone is not None:
            phone.stop()
        if cam is not None:
            cam.stop()
        voice.stop()
        session.close()  # after the voice, whose last results are saved too
        if screen is not None:
            screen.close()
        print(f"Logs saved to {log_path} and {speech_log_path}")
    return session.id


if __name__ == "__main__":
    main()
