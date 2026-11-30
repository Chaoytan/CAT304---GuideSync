# CAT304 - GuideSync
CAT304 feasibility study of a low-cost camera-and-voice interface for people with visual impairments. It is **not** a safe navigation aid.

Pipeline: camera (`src/capture.py`) -> YOLO11n detection & persistence filter (`src/detection.py`) -> five-class priority (`modules/obstacle_analyzer.py`) & optional ArUco checkpoint/route (`modules/direction_checkpoint.py`) -> priority TTS (`modules/tts`).

Only YOLO11n is machine learning; persistence filtering, priority rules, ArUco checkpoint matching (classical CV), and speech selection are rule-based.

## Setup
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt          # CPU / general install
python -m pip install -r requirements-gpu.txt      # optional: tested CUDA 13.2 PyTorch build
```

## Run
```powershell
$env:CAM_INDEX = "1"                          # find yours with: python scripts\find_cam.py
python main.py                                # live camera (YOLO11n)
python main.py --source "http://...:8080/video"  # IP camera stream or video file
python main.py --fake --no-voice              # FakeDetector scenario (no camera/YOLO)
python main.py --route basic                  # obstacle + 3-marker ArUco route guidance
python main.py --route lounge                 # obstacle + 6-marker branching lounge route

python -m scripts.checkpoint_demo             # Module 2 sample route (no camera/YOLO)
python -m scripts.checkpoint_demo --lounge    # Module 2 branching lounge route sample
python -m modules.tts --engine console        # Module 3 interactive TTS demo (no audio)
python -m scripts.tts_replay                  # Module 3 baseline vs suppression replay
```
Keys in the `main.py` debug preview window (wearer hears speech only):
- `q`: quit
- `m`: mute/unmute (pause/resume routine speech)
- `v`: repeat last spoken message
- `s`: speak summary of recent objects
- With `--route`: `c` confirm checkpoint, `l`/`r` choose branch (`lounge`), `x` reset route

Each `main.py` run writes a CSV (`time`, `fps`, `latency_ms`, `n_detections`, `message`, `checkpoint_status`) to `logs/`.

Camera & detector scripts (read `CAM_INDEX`): `scripts/find_cam.py`, `scripts/preview.py`, `scripts/fps_test.py`, `scripts/marker_test.py`, `scripts/run_detector.py`, `scripts/fake_demo.py`, `scripts/checkpoint_demo.py`.

## Tests
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

## Project layout
| Path | Purpose |
|---|---|
| `src/` | Module 1 YOLO11n detector, threaded camera capture, persistence filter, fake detector, evaluation, overlay, central `src/config.py` |
| `modules/obstacle_analyzer.py` | Rule-based priority helper restricted to the five target classes |
| `modules/direction_checkpoint.py`, `modules/lounge.py` | ArUco checkpoint reader, linear & branching route state machines |
| `modules/routes/route.json`, `modules/routes/lounge.json` | Checkpoint and lounge route cue configurations |
| `modules/voice_guidance.py`, `modules/tts/` | Thread-safe priority TTS queue, cooldown suppression, staleness check, `pyttsx3` Zira engine |
| `main.py`, `ui/dashboard.py` | Pipeline integration, team debug overlay, logging |
| `scripts/`, `sample_data/` | Camera diagnostics, detector evaluation/demos, checkpoint demo, TTS replay & sample sequence |
| `tests/` | Unit and integration tests for all modules and UI |
| `docs/` | Detailed Module 2 checkpoint & Module 3 TTS guides |

## Notes
- Tested on Windows, Python 3.12.
- **Model & classes:** Pretrained `yolo11n.pt` (git-ignored, placed in repo root) restricted to five classes: `person`, `chair`, `backpack`, `bottle`, `dining table`.
- **No distance claims:** Messages report object and horizontal zone only (e.g., `Chair, centre of view.`).
