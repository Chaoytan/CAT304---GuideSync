# GuideSync Module 2: Direction and Checkpoint
This module lives under `src/navigation/` (with route configs in `src/navigation/routes/`), tests under `tests/`, and the standalone demo under `scripts/navigation/checkpoint_demo.py`. Run commands from the repository root. This add-on does not replace Module 1 or require YOLO weights.

## First run (Windows terminal)
```powershell
python -m scripts.navigation.checkpoint_demo
python -m unittest discover -s tests -t .
```

No extra packages needed for those two commands. A visible marker is an observation, not proof that the wearer has arrived.

## Physical desk test
Use the same Python environment that runs `scripts/camera/marker_test.py`. Check:
```powershell
python -c "import cv2; print(cv2.__version__, cv2.aruco.ArucoDetector)"
```

```powershell
python -m scripts.navigation.checkpoint_demo --print-markers
```
Print each PNG on white paper with its white margin intact. The sample route uses dictionary `DICT_4X4_50`. Replace the example names and one-way cues in `src/navigation/routes/route.json` with your team's actual route before a route demonstration.

```powershell
python scripts/camera/find_cam.py
python -m scripts.navigation.checkpoint_demo --camera 3
```
Replace `3` with the external camera index on your laptop. Show marker 10, then 20, then 30. Press `c` while the expected marker is visible to simulate confirmation (this standalone demo does not confirm by itself; `main.py` does, see `src/navigation/auto_confirm.py`); `r` resets and `q` quits.

## How the files work
- `src/navigation/direction_checkpoint.py`: `locate_objects()`, `MarkerReader`, `Route`, and `process_frame()`. Uses `src/navigation/routes/route.json` (`DICT_4X4_50`).
- `src/navigation/lounge.py`: `LoungeRoute` for the six-marker branching route configured in `src/navigation/routes/lounge.json` (`DICT_4X4_100`).
- `scripts/navigation/checkpoint_demo.py`: examples, marker printing, and standalone desk testing.
- `tests/test_direction_checkpoint.py`, `tests/test_checkpoint_integration.py`, `tests/test_lounge.py`: position boundaries, invalid inputs, sequence mistakes, confirmation, lounge branching, and reset tests.

## Team interface
```python
from src.navigation.direction_checkpoint import MarkerReader, Route, process_frame

reader, route = MarkerReader(), Route()
dh, dw = resized_frame.shape[:2]
event = process_frame(frame, detections, frame_id, captured_at, reader, route,
                      detector_size=(dw, dh))
```

## Optional lounge route
```powershell
python -m scripts.navigation.checkpoint_demo --lounge
python -m unittest -v tests.test_direction_checkpoint tests.test_checkpoint_integration tests.test_lounge
python -m scripts.navigation.checkpoint_demo --lounge --print-markers
python -m scripts.navigation.checkpoint_demo --lounge --camera 1
```

If several markers are visible, `MarkerReader` keeps only the nearest: a marker is ignored when the biggest one looks more than `MARKER_MAX_SIZE_RATIO` (1.5) times bigger. Print all markers at the same size, and put 20 and 30 at about the same distance from the wearer.

In the preview: `c` confirms an ordinary visible checkpoint, `l`/`r` selects left/right only while both 20 and 30 are visible, `x` resets, `q` quits. `DICT_4X4_50` cannot encode 50 or 60; the lounge generator and reader both use `DICT_4X4_100`.

```python
from src.navigation.lounge import LoungeRoute
from src.navigation.direction_checkpoint import MarkerReader, process_frame

route = LoungeRoute()
reader = MarkerReader(route.dictionary_name)
```
