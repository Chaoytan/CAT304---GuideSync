# CAT304 - GuideSync
CAT304 feasibility study of a low-cost camera-and-voice interface for people with visual impairments. It is **not** a safe navigation aid.

Pipeline: camera (`src/capture.py`) -> YOLO11n detection & persistence filter (`src/detection.py`) -> five-class priority (`src/obstacle_analyzer.py`) & optional ArUco checkpoint/route (`src/navigation/`) -> priority TTS (`src/tts/`).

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
$env:CAM_INDEX = "0"                                  # only if your camera is not index 1 (the default); find yours with: python scripts\camera\find_cam.py
python main.py                                        # live camera (YOLO11n)
python main.py --source "http://...:8080/video"       # IP camera stream or video file
python main.py --fake --no-voice                      # FakeDetector scenario (no camera/YOLO)
python main.py --route basic                          # obstacle + 3-marker ArUco route (DICT_4X4_50)
python main.py --route lounge                         # obstacle + 6-marker lounge route (DICT_4X4_100)
python main.py --route lounge --distance --phone      # also say distances, and allow a phone remote

python -m scripts.navigation.checkpoint_demo          # Module 2 sample route (no camera/YOLO)
python -m scripts.navigation.checkpoint_demo --lounge # Module 2 branching lounge route sample
python -m src.tts --engine console                    # Module 3 interactive TTS demo (no audio)
python -m scripts.tts.replay                          # Module 3 baseline vs suppression replay
```
Keys in the `main.py` debug preview window, also listed on the left of the window (wearer hears speech only):
- `q`: quit
- `m`: mute/unmute (while muted, only camera and failure warnings are spoken; confirming, choosing a branch and the other phone actions are not done and say "You are muted. Unmute to continue.")
- `v`: repeat last spoken message
- `s`: speak summary of recent objects, and show it in full with the recently spoken messages (press again to close and stop it; while muted it is only shown)
- `a`: session analysis: this session beside the last 10 on the same route (press again to close). It covers the camera picture, so open it after the walk or while the wearer stands still
- `f`: full screen on/off (starts in full screen)
- With `--route`, a checkpoint is confirmed by itself after its marker was in view within about 2 metres for 1 second (`AUTO_CONFIRM_S` in `src/config.py`; `None` = only by hand). At the lounge junction the wearer still chooses left or right on the phone, or the operator with `l`/`r`. Nothing is confirmed while muted.
- With `--route`: `c` confirm checkpoint by hand, `l`/`r` choose branch (`lounge`), `x` reset route. `c`, `l` and `r` work only within about 2 metres of the marker, so that an instruction such as "turn right here" is not given too early. This needs the right marker size: 15 cm, or give yours with `--marker-cm` (also without `--distance`).

### Distance and phone remote (optional, off by default)
- `--distance`: route cues start with the approximate distance to the marker (`Marker about 2 metres away. Second junction ...`), and later updates say only the distance. Objects get a rough estimate (`Chair, centre of view, about 2 metres.`): less than 1, about 1, 2 or 3, or more than 3 metres. If the printed black square is not 15 cm wide, give its size, e.g. `--marker-cm 16.5`.
- `--phone`: prints an address and shows a QR code. Open it on a phone on the same Wi-Fi and use the whole screen without looking: tap = confirm, swipe left/right = choose a branch, up = repeat, down = mute. Screen readers use swipes themselves, so add `/buttons` to the address for normal big buttons. The phone is only a remote: camera, detection and speech stay on the laptop. The address changes on every run.

Each `main.py` run writes a CSV (`time`, `fps`, `latency_ms`, `n_detections`, `message`, `checkpoint_status`) to `logs/run_<time>.csv`. `fps` is the real number of frames handled per second, including drawing the window (older logs left the drawing out, so they show higher numbers); `latency_ms` is the time for markers and detection only. Speech results (`time`, `event`, `reason`, `kind`, `priority`, `latency_s`, `text`) go to `logs/speech_<time>.csv`; messages held back by the cooldown or muting are not listed.

### Session results
Every run is also saved in an SQLite database, `logs/guidesync.db`: route progress, speech results, camera losses and speed. No pictures, video or names are stored; use a code for the person testing, e.g. `python main.py --route lounge --tester P1`. Use one run for each walk. Results are saved while running, and if the database fails the guidance goes on without it.
```powershell
python -m scripts.report                    # list the sessions and the averages
python -m scripts.report --session 12       # everything about one session
python -m scripts.report --export reports   # CSV files for Excel
```
- **Route time** is from the first to the last confirmed checkpoint, so waiting before it does not count. The first checkpoint is confirmed as soon as the wearer stands near its marker, so start walking right after the first "Confirmed".
- **Speech delay** is the median time from a message being made to the voice starting. It includes waiting for the sentence before it.
- Averages leave out video files, the fake demo, and runs in which nothing was tried.
- The results show how the system performed, not whether a detection was correct.

## Tests
```powershell
.\venv\Scripts\python.exe -m unittest discover -s tests -t . -v
```

## Project layout
| Path | Purpose |
|---|---|
| `main.py` | Main pipeline entry point |
| `src/config.py` | Single central configuration for all modules |
| `src/capture.py`, `src/detection.py`, `src/detection_types.py`, `src/fake_detector.py`, `src/evaluation.py`, `src/overlay.py` | Module 1: threaded capture, YOLO11n detector, persistence filter, fake detector, evaluation, detector overlay |
| `src/zones.py` | The one left / centre / right rule, used by all modules |
| `src/obstacle_analyzer.py` | Rule-based priority helper restricted to the five target classes |
| `src/navigation/` | Module 2: ArUco checkpoint reader (`direction_checkpoint.py`), automatic confirmation (`auto_confirm.py`), `LoungeRoute` (`lounge.py`), and `routes/*.json` |
| `src/voice_guidance.py`, `src/tts/` | Module 3: `VoiceGuidance` facade and priority TTS engine (`pyttsx3` Zira, cooldown, staleness check) |
| `src/distance.py` | Optional distance to markers and rough distance to objects (`--distance`) |
| `src/phone_remote.py` | Optional phone remote web page (`--phone`) |
| `src/session_store.py`, `scripts/report.py` | Session results in SQLite, and the report on them |
| `src/dashboard.py` | Team dashboard (status, route progress and key panel; camera picture with labelled boxes and zones; message bar) |
| `scripts/camera/` | Camera diagnostics (`find_cam.py`, `preview.py`, `fps_test.py`, `marker_test.py`) |
| `scripts/detection/` | Detector demos, evaluation, dataset import, fine-tuning, threshold tuning (`run_detector.py`, `train.py`, etc.) |
| `scripts/navigation/` | Standalone ArUco checkpoint demo (`checkpoint_demo.py`) |
| `scripts/tts/` | TTS checks & replay (`check_output.py`, `replay.py`, `simulate_detector.py`, `stress_interrupt.py`) |
| `tests/` | Unit and integration tests for all modules and UI |
| `docs/`, `sample_data/` | Module 2 & 3 guides and sample TTS replay sequence |

## Notes
- Tested on Windows, Python 3.12.
- **Model & classes:** `models/yolo11n_guidesync_v1.pt` (included) is Ultralytics YOLO11n fine-tuned on our own labelled images, restricted to five classes: `person`, `chair`, `backpack`, `bottle`, `dining table`. Its confidence thresholds are in `src/config.py`; always change the model and its thresholds together.
- **Baseline:** the pretrained `yolo11n.pt` is not included. It is only needed as the starting point for `scripts/detection/train.py`.
- **Credit:** YOLO11 is by [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
- **Left / centre / right:** `centre` means in the walking path, about 0.35 m to each side of straight ahead; `left` and `right` mean beside it, near that wall. The rule uses the rough object distance, so it also works in a narrow corridor. It follows the head: when the wearer looks to the side, "straight ahead" moves too. The width was chosen with a simulation, not with real photos. Change `PATH_HALF_WIDTH_M` in `src/config.py` to adjust it, or set it to `None` for the fixed 40 / 20 / 40 zones.
- **Distance:** By default, messages report object and horizontal zone only (e.g., `Chair, centre of view.`). With `--distance`, object metres are a rough estimate that assumes the object is as big as the ones in our 3 m reference photos; it is not a measurement. Its accuracy at other distances has not been measured.
- **Speech order:** Route cues are spoken before objects and stop an object sentence that is being spoken. An object is not repeated for 5 seconds, unless it moves from the side into the centre. The speech rate is 200 words per minute; set `SPEECH_RATE` to change it.
