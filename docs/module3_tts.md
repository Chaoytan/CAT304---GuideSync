# GuideSync – Text-to-Speech module (Module 3)

Offline speech output for the GuideSync prototype (proposal §5.2). It accepts **any**
input style from earlier modules, decides what is worth saying, and speaks it through
`pyttsx3` (Windows SAPI5) with `VoiceGuidance` in `src/voice_guidance.py` integrating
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

## 2. How to test it
From the repository root:

```powershell
# 1. Logic tests, no audio needed
.\venv\Scripts\python.exe -m unittest discover -s tests -t . -v

# 2. Text & phrasing check (and optionally --speak for real voice)
.\venv\Scripts\python.exe -m scripts.tts.check_output

# 3. End-to-end detector -> TTS simulation (no camera/YOLO needed)
.\venv\Scripts\python.exe -m scripts.tts.simulate_detector

# 4. Interactive demo (use --engine console for no audio)
.\venv\Scripts\python.exe -m src.tts
tts> /check

# 5. Interruption stress test (checks camera-lost interrupt latency)
.\venv\Scripts\python.exe -m scripts.tts.stress_interrupt

# 6. Baseline vs. suppression comparison
.\venv\Scripts\python.exe -m scripts.tts.replay sample_data/tts_sequence.jsonl
```

## 3. Programmatic usage
```python
from src.tts import create_manager, SpeechConfig, AdapterOptions

tts = create_manager("pyttsx3", rate=160, voice="zira")
tts.submit("Hello")
tts.submit({"type": "marker", "marker_id": 1, "name": "Junction A", "route_text": "The planned route continues left."})
tts.submit({"type": "system", "event": "camera_lost"})
tts.close()
```

## 4. Files
```
src/tts/message.py            Message + Priority
src/tts/adapters.py           any input -> Messages
src/tts/engine.py             Pyttsx3Engine (own thread, interruptible, cached voice/rate setup), ConsoleEngine, FakeEngine
src/tts/manager.py            SpeechManager (rules, queue, log, stats)
src/tts/__main__.py           interactive demo (/check, /lat, /trace, ...)
src/voice_guidance.py         VoiceGuidance facade used by main.py
scripts/tts/check_output.py       phrasing verification
scripts/tts/simulate_detector.py  detector -> TTS simulation
scripts/tts/stress_interrupt.py   interrupt latency stress test
scripts/tts/replay.py             baseline vs suppression comparison
sample_data/tts_sequence.jsonl
tests/test_tts_adapters.py, tests/test_tts_manager.py, tests/test_tts_engine.py
```
