# CLAUDE.md — Toy Sorty: Autonomous Toy-Sorting Mobile Manipulator (EE & Applied Physics capstone)

## What this project is
Perception stack for a mobile manipulator that detects medium-sized toys (Toy Type 1 = interlocking
building blocks; Kapla planks planned), localizes them in 3D, and sorts them into bins.
Team repo: `github.com/ozhershko/toy-sorty` (**public**). Module folders: `vision/` (this work),
`navigation/`, `manipulation/`, `firmware/`, `integration/`, `tests/`, `docs/`.

Two-stage pipeline (see `docs/ARCHITECTURE.md`):
1. **2D detection (ML):** fine-tuned YOLO11n (`ultralytics`) on RGB → boxes + confidence.
2. **3D localization (deterministic geometry):** consensus depth of the inner box region, aligned to
   color, + lens model and calibration → `(X, Y, Z)` in the base frame. **No ML is trained on depth maps.**

**Decision rule (Reject Option):** `conf >= 0.85` → SORT into class bin · `0.25 <= conf < 0.85` →
UNSORTED / reject bin · `conf < 0.25` → ignored. **Target: sorting precision > 90–95%** at 0.85.
Constants live in `vision/common.py`.

Roadmap/status: `docs/ROADMAP.md`. Output/metric definitions: `vision/README_RESULTS.md`.

## Directory map
Keep the root to these folders. Code and docs are tracked in git; `data/`, `experiments/` and
`docs/course/` are local only (git-ignored; the repo is public).
```
final_project/
├── vision/          tracked: perception code (this work) + README_RESULTS.md
├── docs/            tracked: ARCHITECTURE.md, ROADMAP.md
│   └── course/      local: milestone .docx files, course guidelines, README_RESULTS_HEBREW.md
├── data/            local: everything that is input to training
│   ├── depth_camera_record/<session>/*.db3   raw RealSense bags, one subfolder per session
│   ├── extracted_images/                     ~594 cleaned 1280x720 frames, vid00–vid23 (V1 set)
│   ├── extracted_images_2026-12-15/          1,833 clean frames, vid24–vid57 (≈1,254 train / 249 valid / 330 test)
│   ├── seed_2026-12-24/                      67 seed frames (55 train / 12 valid), copies; labeled in Roboflow v2
│   ├── nonsense/                             rejected frames (keep); blur_2026-12-15/ = 1,756 auto-rejected
│   ├── datasets/dataset_vN/                  Roboflow exports (dataset_seed_2cls = Roboflow v2: v1 + seed, 2 classes)
│   └── auto_labels/                          pre-labels for Roboflow review (+ review_queue.csv)
│       ├── auto_labels_v1/                   544 old Lego frames, V1 model (uploaded to Roboflow 2026-12-29)
│       └── auto_labels_2026-12-15/           1,766 new frames, helper model, 2 classes (1,199 / 237 / 330)
├── experiments/     local: everything that is output of training/evaluation
│   ├── runs/<run>/                           training runs (weights/, eval subfolders)
│   ├── results_baseline*/                    zero-shot COCO baselines
│   └── pretrained/                           downloaded starting weights (yolo11n.pt)
└── navigation/ manipulation/ firmware/ integration/ tests/   tracked team scaffold (other modules)
```
| Path | Contents |
|---|---|
| `vision/common.py` | Shared helpers: paths (`DATA_DIR`, `EXPERIMENTS_DIR`, `RUNS_DIR`, `RECORDINGS_DIR`), video split, polygon/box label parser, IoU, matching, protected-folder guard |
| `vision/evaluation.py` | Test-set evaluation: writes `summary.md` (open first), `summary.json`, `annotated_test_images/`, `details/` |
| `vision/sorting_metrics.py` | Class-aware sorting metrics (correct / wrong pile / not a toy / duplicate), confusion, frames, size buckets; unit-tested |
| `vision/compare_runs.py` | Side-by-side table of two or more evaluations on the same test set |
| `vision/check_topics.py`, `vision/extract_frames.py` | `.db3` topic listing; frame extraction (every 2nd frame, drop Laplacian variance < `--blur-threshold`: 80 for V1, 25 for plain floor/room scenes) |
| `vision/baseline_eval.py` | Zero-shot COCO `yolo11n.pt` benchmark |
| `vision/train_and_eval.py`, `vision/eval_only.py` | Fine-tune + evaluate; evaluate existing weights |
| `vision/auto_label.py` | Pre-label unlabeled frames (one or more `--images` folders, skipping frames in `--exclude-dataset` exports) for Roboflow review |
| `vision/check_splits.py` | Check a Roboflow export: every image in its video's split, no video/frame in two splits; boxes per class. Run before every training |
| `vision/pick_seed.py` | Copy a spread-out seed set (2–3 frames per train/valid video) into `<out>/train|valid/` for hand labeling |
| `vision/review_frames.py` | Keyboard review of a frame folder (K keep → move to `--keep-dir`, D skip, U undo, Q quit; resumable) |
| `data/depth_camera_record/` | `camera_records_lego/` (24 bags, 2026-11-24), `camera_records_cubes/` (17), `camera_records_lego_and_cubes/` (15), `camera_records_no_toy/` (2) (2026-12-15). 6 FPS. |
| `data/datasets/dataset_v1/` | Roboflow export v1, 1 class `Lego tile`, 640x640 stretched, **polygon labels**, train ×3 augmented |
| `data/auto_labels/auto_labels_v1/` | 544 pre-labeled frames from V1, grouped by split, plus `review_queue.csv` |
| `experiments/results_baseline/` | **Protected.** Original baseline (class-agnostic numbers are invalid, see below) |
| `experiments/results_baseline_fixed/` | Baseline re-run with the fixed loader |
| `experiments/runs/seed_2cls_helper/` | 2-class helper model (Colab T4, Roboflow v2 = v1 + 67 seed): val mAP@50 0.935, P 0.89, R 0.89. Used only for pre-labeling |
| `experiments/runs/v1_49imgs/` | **Protected V1 run.** `weights/best.pt`, `custom_test_eval/` (invalid), `custom_test_eval_fixed/` (valid) |

`vidNN` = index of the `.db3` among **all** bags under `data/depth_camera_record/` sorted by file name, ignoring
subfolders (`common.list_recordings`): vid00–23 = lego (`vid00` = `20261124_162054.db3`), vid24–40 = cubes,
vid41–55 = lego + cubes, vid56–57 = no toy. `extract_frames.py --list` prints the mapping. Every new video
must be added to `VIDEO_SPLITS` before its frames are labeled.

## Working on two computers
The project is worked on from two computers (this WSL terminal and the Claude desktop app on another
PC). Only git and Roboflow are shared; Claude's own memory is per computer and is **not** shared.
- **Session start:** `git pull` on the current branch, then read `docs/ROADMAP.md` for the latest state.
- **Session end:** update `docs/ROADMAP.md` (what was done, what is next, which local data folders
  changed), keep this file's directory map current, then commit and push.
- **Shared state lives in git:** decisions, rules and status belong in this file or `docs/ROADMAP.md`,
  not only in Claude's memory.
- **Labels live in Roboflow** (`toy-sorting` project): always build datasets from a Roboflow export and
  run `vision/check_splits.py` on it. Local `data/` and `experiments/` folders (git-ignored) can differ
  between computers; copy a folder only when a step on the other computer needs it.
- Explain steps the user does by hand (Roboflow, Colab, terminal) as exact numbered steps: where, in
  what order, steps vs. options. Keep prose out of code blocks.

## Commands
Run from the project root with **Windows-native Python 3.12** (RealSense USB access does not work
through WSL). From WSL, call the same Windows `python.exe` through `/mnt/c/...`.
```powershell
$PY = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
& $PY vision/check_topics.py
& $PY vision/extract_frames.py --list
& $PY vision/extract_frames.py --folders camera_records_cubes --blur-threshold 25 --out data/extracted_images_<tag>
& $PY vision/baseline_eval.py --out-dir experiments/results_baseline_<tag>
& $PY vision/train_and_eval.py --dataset data/datasets/dataset_v2 --run-name v2_full_dataset   # --epochs 2 for a smoke test
& $PY vision/eval_only.py --run-dir experiments/runs/<run> --eval-name <new_subfolder>
& $PY vision/compare_runs.py experiments/runs/<run_a>/<eval> experiments/runs/<run_b>/<eval>
& $PY vision/auto_label.py --out data/auto_labels/auto_labels_<tag>
& $PY vision/review_frames.py --src data/nonsense/blur_2026-12-15 --keep-dir data/extracted_images_2026-12-15
```
Every output folder must be new. The scripts refuse to write into an existing folder or into
`v1_49imgs/` / `experiments/results_baseline/`. Deps: `ultralytics opencv-python numpy pandas matplotlib rosbags pyrealsense2`.
Heavy training can run on Colab (T4); copy the run back to `experiments/runs/<run>/`.

## Hard rules
1. **English only** in code, comments, docstrings, logs, commit messages, and docs.
2. **Split by video, never by frame** (`VIDEO_SPLITS` in `vision/common.py`). Adjacent frames are
   near-duplicates, so mixing them leaks data. Lego: train vid00–16, valid vid17–20, test vid21–23.
   2026-12-15 sessions (toy count grows within each session): valid = 27, 34, 37, 45, 52;
   test = 30, 39, 48, 54, 57; all other new videos are train. Spread valid/test across each session.
3. **Never overwrite** `experiments/runs/v1_49imgs/` or `experiments/results_baseline/`. Use a new
   run name or folder for every experiment.
4. **D435i Min-Z:** depth is `0` (invalid) closer than ~28–30 cm at 848x480/1280x720 (~16–20 cm at
   424x240/640x480). Mount the camera ≥ 35–45 cm above the pickup plane. Treat `0` as "no reading".
5. **Occlusion rule:** label and target only toys that are ≥ 50–60% visible.
   **Labeling rules (2 classes):** `cube` = foam cube, with or without dots; `Lego tile` = any
   building brick. Bricks **interlocked** (need force to separate) = one box; toys only resting on
   or touching each other = one box each. Interlocked stacks are rare by design (too heavy for the
   gripper). Frames with no toys stay in, with no boxes. Class names are exact: `cube`, `Lego tile`.
6. Python 3.12, type hints, `pathlib.Path`. Reuse `vision/common.py` instead of copying helpers.
7. **The repo is public:** never commit images, recordings, datasets, weights, credentials, or course
   documents. Use the team workflow: branch → push → pull request.
8. **Keep the folder tidy:** nothing new at the root. Inputs go under `data/`, outputs under
   `experiments/`, local course/report files under `docs/course/`. Remove empty or duplicate folders
   and `__pycache__/`, and keep the directory map above up to date.

## Label formats
`dataset_v1` labels are polygons (`cls x1 y1 … xn yn`). Auto-labels are boxes (`cls xc yc w h`).
`common.parse_yolo_row` handles both. The original root scripts read polygons as boxes, which made
`v1_49imgs/custom_test_eval/` and the class-agnostic numbers in `experiments/results_baseline/` **invalid**. Use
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
