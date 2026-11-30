# GuideSync – Text-to-Speech module (Module 3)

Offline speech output for the GuideSync prototype (proposal §5.2). It accepts **any**
input style from earlier modules, decides what is worth saying, and speaks it through
`pyttsx3` (Windows SAPI5) with `VoiceGuidance` in `modules/voice_guidance.py` integrating
it into `main.py`.

```
 anything ──► adapters ──► Message ──► SpeechManager ──► SpeechEngine ──► earphones
 (str, dict,   (normalise)  (one      (priority, cooldown,  (pyttsx3 /
  detections,               type)      staleness, queue,     console / fake)
  markers...)                          pause, user requests)
```

## 1. Prerequisites (Windows)

- Python 3.9+ (3.10–3.12 recommended)
- `pyttsx3`, `pywin32`, `comtypes` (included in root `requirements.txt`)
- An English Windows voice (e.g. Microsoft David / Zira)

No camera, YOLO or OpenCV is needed to test this module. No internet is needed after install.

## 2. How to test it

From the repository root:

```powershell
# 1. Logic tests, no audio needed
.\venv\Scripts\python.exe -m unittest discover -s tests -t . -v

# 2. Text & phrasing check (and optionally --speak for real voice)
.\venv\Scripts\python.exe -m scripts.tts_check_output

# 3. End-to-end detector -> TTS simulation (no camera/YOLO needed)
.\venv\Scripts\python.exe -m scripts.tts_simulate_detector

# 4. Interactive demo (use --engine console for no audio)
.\venv\Scripts\python.exe -m modules.tts
tts> /check

# 5. Interruption stress test (checks camera-lost interrupt latency)
.\venv\Scripts\python.exe -m scripts.tts_stress_interrupt
```

At the `tts>` prompt:
- `hello there` — speaks plain text
- `/det chair 0.9 left` — `"Chair, left of view."`
- `/spam chair 20` then `/stats` — repeat suppression stats
- `/marker 1 Junction A | The planned route continues left.` — route cue
- `/marker unknown` — `"Unrecognised marker."`
- `/sys camera_lost` — interrupts routine speech and says the failure notice
- `/repeat`, `/summary` — bypass cooldown and jump the queue
- `/pause`, `/resume` — pause/resume routine announcements
- `/lat`, `/trace` — inspect submission-to-onset latency and event timeline
- `/log run1.csv` — export event log (with latency)

Extra options: `--rate 160 --volume 0.9 --voice zira --cooldown 5 --object-ttl 2 --no-suppression --recreate`.

**Baseline vs. suppression comparison**:
```powershell
.\venv\Scripts\python.exe -m scripts.tts_replay sample_data/tts_sequence.jsonl
```

## 3. Input from Object Detection & Pipeline
Detector `Detection` records (dicts or objects) are read by field name:
- `class_name` / `label` → spoken object label (multi-zone groups say `"Two chairs, left and right of view."`)
- `zone` / `position` (`left`, `centre`/`center`, `right`) → **wins over bounding box**; falls back to `box_xyxy`/`bbox` + `frame_width` if missing/invalid
- `timestamp` (`time.monotonic()` of the camera frame) → becomes `Message.created_at` so staleness (2 s) and logged latency count from capture time
- `modules/voice_guidance.py` wraps `SpeechManager` in `VoiceGuidance`, used directly by `main.py` (with `--route basic` / `--route lounge` forwarding Module 2 cues as `KIND_ROUTE` `HIGH`-priority speech, `v` repeat, `s` summary, `m` mute/pause).

## 4. Files
```
modules/tts/message.py            Message + Priority
modules/tts/adapters.py           any input -> Messages (includes ObstacleAnalyzer, detector zone/timestamp & Module 2 events)
modules/tts/engine.py             Pyttsx3Engine (own thread, interruptible, cached voice/rate setup), ConsoleEngine, FakeEngine
modules/tts/manager.py            SpeechManager (rules, queue, log, stats)
modules/tts/__main__.py           interactive demo (/check, /lat, /trace, ...)
modules/voice_guidance.py         VoiceGuidance facade used by main.py
scripts/tts_check_output.py       phrasing verification
scripts/tts_simulate_detector.py  detector -> TTS simulation
scripts/tts_stress_interrupt.py   interrupt latency stress test
scripts/tts_replay.py             baseline vs suppression comparison
sample_data/tts_sequence.jsonl
tests/test_tts_adapters.py, tests/test_tts_manager.py, tests/test_tts_engine.py
```
