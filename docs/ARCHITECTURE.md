# System architecture

The Pi-side Python 3.12 code consumes typed contracts from integration/contracts.py. The active composition root is integration/simulate.py. Offline training is separate. No ROS, SLAM or cloud service participates in control.

```text
Camera --> timestamped BGR + aligned optical Z --> Detector --> identity + visible fraction
                      |                              |
                      +--> TapeZones        Geometry + policy
                                 |                  |
                                 +----> Mission <---+----- Safety / Calibration
                                           |
                    Feedback pulses ---- RobotTransport ---- ESP32 watchdog
                                           |
                       LoadAwareMotionPlanner + Manipulation
                                           |
                               independent ArmObservation
```

### Transition rules

| States | Exit condition |
|---|---|
| Init, handshake, calibrate | Stop confirmed, HELLO, verified calibration, observed empty reference and explicit enable |
| Scan, select | Fresh eligible target or another cleared view. Repeated clear scans plus full heading coverage of the current scan end in COMPLETE. INCOMPLETE means that toys which should have been sorted remain |
| Approach, align | Same track, label and destination, valid depth and visibility. Below the depth range a bounded number of steps may use RGB and the height measured before. Stop after each pulse, require a second aligned observation. Bound reacquisition |
| Plan, pick/lift, verify grasp | Feasible sampled path and clear sweep, actual pose and retained object. Skip infeasible paths |
| Search zone, transport | Bounded scan for one matching outline, stopped pulse corrections and independent hold checks |
| Place, verify place, rescan | Valid interior with clearance, feasible path, empty grip and positive destination evidence. Retire the track only then, and confirm in the next scan that the toy lies inside a zone |
| Fault, recover, stop | Latch first. Only a camera interruption or missed pick at an independently verified empty reference can retry. Each toy and the camera have separate budgets. Recheck calibration and handshake. Otherwise require the operator |

State entry logs include deadlines on the controller clock. Per-state deadlines, motion counts, hold duration, global time and a step budget limit retries. Devices must bound blocking operations themselves. A cooperative host deadline cannot interrupt a driver. A failed stop is unconfirmed. Any unexpected exception also stops the mission and still produces a report. If a toy may still be in the gripper, the report says so and tells the operator what to do. Frames carry their exposure time. The mission discards those from before a motion ended and settled. The microcontroller protocol has its own lease and refuses uncommissioned motion.

Known labels at or above sort go to their assigned colors. Several class hypotheses for one toy lower its confidence. Remaining detections at or above minimum may use the optional reject color only under the same geometry and manipulation gates. Confidence cannot certify visibility or mass. Toy selection prefers a nearby visible class target. Re-observation can reveal previously hidden targets. World truth and synthetic time are confined to adapters and verification.

### Load and observation model

Each local rotation acts before its outgoing link translation. COM offsets are in that rotated link frame. For joint j sum all downstream (COM minus pivot) cross gravitational force vectors, including the upper payload plus uncertainty at the tool, then project onto the transformed axis. Also check the horizontal first moment about the base against a configured conservative cap. Interpolate joint waypoints with cubic smoothstep, binding peak speed and acceleration, sampling joint and TCP bounds and floor clearance. Apply a heuristic dynamic multiplier and margin before comparing each axis with its safe torque. The base axis carries no gravity load, so add its inertia torque separately. The plan includes claw events with a dwell and a wrist angle, and rejects toys that do not fit the jaws. Rank alternatives by peak utilization with exposure, hold, extension and duration penalties. The synthetic yaw/two-pitch IK tries both elbow signs and two lift heights. A physical solver must preserve actual branch continuity, wrist and jaw loads, collisions and calibration. These static estimates cannot certify thermal limits, tipping on acceleration, backlash or supply capacity.

GroundTracker keeps identities in the floor plane with a small Kalman filter. Pulses predict the base motion, and tape zones and known toys correct it. The estimate serves identity only, never navigation or placement.

ArmFaultDetector compares independent feedback with expected state. A sag symptom does not by itself invalidate a rigid body transform. RecoveryController permits no blind release, re-homing or torque override. See [calibration](CALIBRATION_GUIDE.md), [protocol](COMMUNICATION_PROTOCOL.md) and [integration](INTEGRATION_GUIDE.md).

## Historical offline pipeline

End-to-end perception for the autonomous toy-sorting mobile manipulator, from offline data
collection to live 3D localization and arm commands.

```
 OFFLINE (implemented)                                           ORIGINAL LIVE PROPOSAL
 ─────────────────────                                           ──────────────
 RealSense Viewer ─► data/depth_camera_record/<session>/*.db3         D435i (pyrealsense2)
        │  extract_frames.py (SQLite + rosbags CDR)                 │ color + depth, rs.align(color)
        ▼                                                           ▼
 data/extracted_images/vidNN_frameNNNN.jpg                            YOLO11 best.pt ─► boxes + conf
        │  manual cleaning + Roboflow labeling                      │ reject option + occlusion rule
        ▼                                                           ▼
 dataset_vN/ (video-level split) ──► train_and_eval.py ──► best.pt ─► depth @ box center ─► (X,Y,Z)_cam
        ▲                               │                           │ hand-eye extrinsics
        │  auto_label.py (planned)      ▼                           ▼
        └──────────────── experiments/runs/<RUN>/     arm controller ─► pick ─► bin
```

---

## 1. Data acquisition (offline)

- **Sensor:** Intel RealSense D435i, firmware 5.17.3.10, SDK v2.59.2.
- **Recording:** RealSense Viewer, saved as ROS 2 SQLite3 bags (`.db3`) at 6 FPS, one subfolder of
  `data/depth_camera_record/` per session/content:
  - `camera_records_lego/`: 24 bags, building blocks (2026-11-24) → vid00–vid23
  - `camera_records_cubes/`: 17 bags, cubes (2026-12-15) → vid24–vid40
  - `camera_records_lego_and_cubes/`: 15 bags, mixed scenes (2026-12-15) → vid41–vid55
  - `camera_records_no_toy/`: 2 bags, empty background (2026-12-15) → vid56–vid57
- **Video index:** `vidNN` is the position of the bag in **all** bags sorted by file name (timestamp),
  ignoring subfolders (`common.list_recordings`). Moving bags between subfolders never renumbers them;
  new recordings get higher indices. `python vision/extract_frames.py --list` prints the mapping.
- **Topics** (from `check_topics.py`):
  - Color: `/device_0/sensor_1/Color_0/image/data` (1280x720)
  - Depth: `/device_0/sensor_0/Depth_0/image/data`
- **Scene coverage (Toy Type 1):** building blocks in several colors and shapes, shown alone, in
  groups, and on an empty background. The empty frames give the model hard negatives.

## 2. Frame extraction — `extract_frames.py`

- Writes only into a new `--out` folder; `--folders` limits it to some subfolders.
- Opens each `.db3` directly with `sqlite3`. No `metadata.yaml` or ROS install is needed.
- Deserializes `sensor_msgs/Image` CDR blobs with `rosbags` (`Stores.LATEST`, falling back to
  `ROS2_HUMBLE`), then converts `rgb8` and `yuyv` frames to BGR.
- Keeps every 2nd frame (`SAMPLE_EVERY_N = 2`, about 3 FPS).
- Drops blurry frames when the Laplacian variance is below `--blur-threshold` (default 80.0, tuned on
  the textured workbench of V1). Plain floor/room scenes score much lower even when sharp (sharp ≈ 35–40,
  motion blur ≈ 14), so the 2026-12-15 sessions were extracted with 25: 231 frames at 80 → 3,055 at 25. That kept too
  many blurry frames, so a second pass on the JPEGs kept score ≥ 40 plus the 10 sharpest frames per
  video (1,274 frames). Frame names are unchanged by that pass.
- Names output `vidNN_frameNNNN.jpg`, where `NN` is the index of the bag in sorted filename order.
  The **`vidNN` prefix is the grouping key for the leakage-free split.**
- Manual pass afterward: frames with hands were deleted, and rejected frames went to `data/nonsense/`.
  Result: about 593 usable frames from 20 videos.

## 3. Labeling and dataset versions (Roboflow bootstrap loop)

Workspace `Toy Sorting` → project `toy-sorting`, exported in YOLOv8/YOLO11 format.

| Version | Source images | Split (by video) | Labels | Notes |
|---|---|---|---|---|
| `dataset_v1` | 49 (26 / 8 / 15) | train vid00–16 · valid vid17–20 · test vid21–23 | Manual **polygons**, 1 class `Lego tile` | 640x640 stretch; train ×3 augmentation (h-flip, ±20% brightness) → 78 train files |
| `dataset_v2` (planned) | ~594 lego + 2026-12-15 sessions (+ future sessions) | `VIDEO_SPLITS` in `vision/common.py` | 2 classes (`Lego tile`, `cube`): v1 manual + auto-labels reviewed in Roboflow | Auto-labels come out as **boxes** |

**Bootstrap loop** (the next step):
1. Train a small model on a few manual labels (V1, done).
2. `vision/auto_label.py` runs `v1_49imgs/weights/best.pt` on the 544 unlabeled frames and writes
   YOLO-box `.txt` files at conf ≥ 0.25 so that recall stays high. Each frame is stretched to 640x640
   to match training; the boxes are normalized, so they apply unchanged to the original 1280x720 frame.
   Output goes to `data/auto_labels/auto_labels_v1/{train,valid,test}/`, assigned by video ID, plus a
   `review_queue.csv` sorted with the most uncertain frames first (no detections, or any box < 0.85).
3. Review images and pre-labels locally. A human corrects boxes, deletes false positives, and adds
   missed toys. The occlusion rule applies here: do not label toys that are less than 50–60% visible.
4. Export `dataset_v2` with the **same video-level split**, train `v2_full_dataset`, and evaluate.
5. Repeat for each new toy class.

Polygons and boxes can be mixed in one detection dataset: Ultralytics then trains on boxes. The fixed
GT loader must accept both formats (see §4).

## 4. Training and evaluation

### `baseline_eval.py` → `experiments/results_baseline/`
Zero-shot COCO `yolo11n.pt` on the test split (`conf = 0.25`, IoU 0.5). The model has no toy class, so
toy-class P, R, and mAP are 0 by definition. The script also records class-agnostic localization hits
and false positives on empty frames (11). Outputs: `baseline_summary.json`, `baseline_per_image.csv`,
`baseline_detections.csv`, and `annotated_images/`.

### `train_and_eval.py`
- Starts from `yolo11n.pt`. Settings: `epochs=80, imgsz=640, batch=8, patience=20`,
  `hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, degrees=15, fliplr=0.5`.
- Runs are saved to `experiments/runs/<name>/` (`project=experiments/runs`), here `experiments/runs/v1_49imgs/`.
- After training, it runs the same evaluation suite as `eval_only.py` on `weights/best.pt`.

### `eval_only.py` → `<RUN_DIR>/custom_test_eval/`
1. `model.val(split="test")` produces official mAP, the PR/F1 curves, and the confusion matrix
   (`ultralytics_val/`).
2. Predicts once at `conf = 0.05` and caches the results.
3. Sweeps thresholds 0.10–0.95 with greedy, confidence-ordered IoU ≥ 0.5 matching. Writes
   `test_threshold_sweep.csv`: TP (sorted), FP, FN (unsorted), sorting precision, recall, rejection
   rate, and FP on empty frames.
4. Writes `threshold_tradeoff.png` (precision against rejection rate).
5. Writes `test_per_image_at_085.csv` and `annotated_test_images/`. Colors: green `SORT` (≥ 0.85),
   orange `UNSORTED` (0.25–0.85), blue = GT.
6. Writes `finetuned_summary.json` and `before_vs_after_comparison.csv` (compared against
   `experiments/results_baseline/`).

> **Fixed 2026-12-02:** the original loader read polygon labels as `cls xc yc w h`, so the GT boxes
> were wrong. That invalidated `v1_49imgs/custom_test_eval/` and the class-agnostic baseline numbers.
> `vision/common.parse_yolo_row` now handles both polygon and box rows. Corrected outputs:
> `v1_49imgs/custom_test_eval_fixed/` and `experiments/results_baseline_fixed/`.

All scripts live in `vision/`. They share `common.py` (paths, split, labels, IoU, guards) and
`evaluation.py` (the suite above), take CLI arguments instead of hard-coded run names, and refuse to
write into existing or protected folders.

### Key metrics
- **Sorting precision** = TP / (TP + FP) among detections with conf ≥ threshold. Target: > 90–95% at 0.85.
- **Rejection rate** = FN / GT, the share of toys sent to the UNSORTED bin or skipped.
- **FP on empty frames.** Target: 0. A false positive here makes the arm grasp at nothing.
