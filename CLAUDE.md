# CLAUDE.md — Toy Sorty: Autonomous Toy-Sorting Mobile Manipulator (EE & Applied Physics capstone)

## What this project is
Perception stack for a mobile manipulator that detects medium-sized toys (Toy Type 1 = interlocking
building blocks; Kapla planks planned), localizes them in 3D, and sorts them into bins.
Team repo: `github.com/ozhershko/toy-sorty` (**public**). Module folders: `vision/` (this work),
`navigation/`, `manipulation/`, `firmware/`, `integration/`, `tests/`, `docs/`.

Two-stage pipeline (see `docs/ARCHITECTURE.md`):
1. **2D detection (ML):** fine-tuned YOLO11n (`ultralytics`) on RGB → boxes + confidence.
2. **3D localization (deterministic geometry):** depth at the box center from `aligned_depth_to_color`
   + pinhole intrinsics → `(X, Y, Z)`. **No ML is trained on depth maps.**

**Decision rule (Reject Option):** `conf >= 0.85` → SORT into class bin · `0.25 <= conf < 0.85` →
UNSORTED / reject bin · `conf < 0.25` → ignored. **Target: sorting precision > 90–95%** at 0.85.
Constants live in `vision/common.py`.

Roadmap/status: `docs/ROADMAP.md`. Output/metric definitions: `vision/README_RESULTS.md`.

## Directory map
Code and docs are tracked in git. Data and runs live at the project root and are git-ignored.
| Path | Contents |
|---|---|
| `vision/common.py` | Shared helpers: paths, video split, polygon/box label parser, IoU, matching, protected-folder guard |
| `vision/evaluation.py` | Test-set evaluation suite (Ultralytics val + threshold sweep + SORT/UNSORTED images) |
| `vision/check_topics.py`, `vision/extract_frames.py` | `.db3` topic listing; frame extraction (every 2nd frame, Laplacian blur < 80 dropped) |
| `vision/baseline_eval.py` | Zero-shot COCO `yolo11n.pt` benchmark |
| `vision/train_and_eval.py`, `vision/eval_only.py` | Fine-tune + evaluate; evaluate existing weights |
| `vision/auto_label.py` | Pre-label unlabeled frames with a trained model for Roboflow review |
| `depth_camera_record/` | 24 ROS 2 `.db3` bags (6 FPS, 2026-11-24). There is no `recordings/` folder. |
| `extracted_images/` | ~593 cleaned 1280x720 frames (+9 Windows-copy duplicates starting with an RTL mark) |
| `dataset_v1/` | Roboflow export v1, 1 class `Lego tile`, 640x640 stretched, **polygon labels**, train ×3 augmented |
| `auto_labels_v1/` | 544 pre-labeled frames from V1, grouped by split, plus `review_queue.csv` |
| `results_baseline/` | **Protected.** Original baseline (class-agnostic numbers are invalid, see below) |
| `results_baseline_fixed/` | Baseline re-run with the fixed loader |
| `runs/detect/runs_toy_sorter/v1_49imgs/` | **Protected V1 run.** `weights/best.pt`, `custom_test_eval/` (invalid), `custom_test_eval_fixed/` (valid) |
| Root `*.py`, root `README_RESULTS*.md` | Old pre-refactor copies; superseded by `vision/` and not tracked |

`vidNN` = index of the `.db3` in sorted filename order (`vid00` = `20261124_162054.db3` … `vid23` = `20261124_173408.db3`).

## Commands
Run from the project root with **Windows-native Python 3.12** (RealSense USB access does not work
through WSL). From WSL, call `/mnt/c/Users/murmo/AppData/Local/Programs/Python/Python312/python.exe`.
```powershell
$PY = "C:\Users\murmo\AppData\Local\Programs\Python\Python312\python.exe"
& $PY vision/check_topics.py
& $PY vision/extract_frames.py
& $PY vision/baseline_eval.py --out-dir results_baseline_<tag>
& $PY vision/train_and_eval.py --dataset dataset_v2 --run-name v2_full_dataset   # --epochs 2 for a smoke test
& $PY vision/eval_only.py --run-dir runs/detect/runs_toy_sorter/<run> --eval-name <new_subfolder>
& $PY vision/auto_label.py --out auto_labels_<tag>
```
Every output folder must be new. The scripts refuse to write into an existing folder or into
`v1_49imgs/` / `results_baseline/`. Deps: `ultralytics opencv-python numpy pandas matplotlib rosbags pyrealsense2`.
Heavy training can run on Colab (T4); copy the run back to `runs/detect/runs_toy_sorter/<run>/`.

## Hard rules
1. **English only** in code, comments, docstrings, logs, commit messages, and docs.
2. **Split by video, never by frame:** `train` = vid00–vid16, `valid` = vid17–vid20, `test` = vid21–vid23
   (`VIDEO_SPLITS` in `vision/common.py`). Adjacent frames are near-duplicates, so mixing them leaks data.
3. **Never overwrite** `runs/detect/runs_toy_sorter/v1_49imgs/` or `results_baseline/`. Use a new
   run name or folder for every experiment.
4. **D435i Min-Z:** depth is `0` (invalid) closer than ~28–30 cm at 848x480/1280x720 (~16–20 cm at
   424x240/640x480). Mount the camera ≥ 35–45 cm above the pickup plane. Treat `0` as "no reading".
5. **Occlusion rule:** label and target only toys that are ≥ 50–60% visible.
6. Python 3.12, type hints, `pathlib.Path`. Reuse `vision/common.py` instead of copying helpers.
7. **The repo is public:** never commit images, recordings, datasets, weights, credentials, or course
   documents. Use the team workflow: branch → push → pull request.

## Label formats
`dataset_v1` labels are polygons (`cls x1 y1 … xn yn`). Auto-labels are boxes (`cls xc yc w h`).
`common.parse_yolo_row` handles both. The original root scripts read polygons as boxes, which made
`v1_49imgs/custom_test_eval/` and the class-agnostic numbers in `results_baseline/` **invalid**. Use
the `*_fixed` folders instead.

## Reference metrics (V1 `v1_49imgs`, test = 15 images / 24 toys / 2 empty frames)
- Ultralytics test: mAP@50 0.985, mAP@50-95 0.870, P 0.857, R 0.999. Validation: best mAP@50 0.867 (epoch 65).
- Reject Option @ 0.85 (`custom_test_eval_fixed/`): **sorting precision 95.7%** (22 TP / 1 FP),
  recall 91.7%, rejection 8.3%, 0 FP on empty frames. At 0.90: precision 100%, rejection 16.7%.
- Baseline COCO `yolo11n.pt`: toy-class mAP 0; 11 FP on empty frames; 5 of 24 toys localized class-agnostically.
- The test set is very small, so a single box moves precision by about 4 percentage points. Treat these numbers as indicative.

## Hardware
Intel RealSense D435i (firmware 5.17.3.10, SDK v2.59.2). Bag topics: color
`/device_0/sensor_1/Color_0/image/data`, depth `/device_0/sensor_0/Depth_0/image/data`.
Robot: Acebott-based mobile base + gripper, ESP32 low-level control, Raspberry Pi / Jetson for perception.
