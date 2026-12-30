# Roadmap

Status as of 2026-12-02.

## ✅ Completed
- [x] D435i firmware recovery and update to 5.17.3.10 (SDK v2.59.2).
- [x] Recorded 24 `.db3` bags of Toy Type 1 (building blocks: single, grouped, empty background) →
      `depth_camera_record/`.
- [x] `check_topics.py`: listed the color and depth topics in the bags.
- [x] `extract_frames.py`: direct SQLite + `rosbags` extraction, every 2nd frame, Laplacian blur filter.
- [x] Manual cleaning: hand frames removed → about 593 frames in `extracted_images/`.
- [x] `dataset_v1`: 49 images labeled in Roboflow (polygons, class `Lego tile`), video-level split
      26 / 8 / 15.
- [x] Baseline: COCO `yolo11n.pt` zero-shot → `results_baseline/` (toy mAP 0, 11 FP on empty frames).
- [x] V1 fine-tuning, `runs/detect/runs_toy_sorter/v1_49imgs/` (80 epochs): validation mAP@50 0.867,
      test mAP@50 0.985 (Ultralytics `val`).
- [x] Evaluation suite (`eval_only.py`): threshold sweep, trade-off plot, SORT/UNSORTED visualizations.
- [x] `README_RESULTS.md` (English) and `README_RESULTS_HEBREW.md`.

## ▶ Next immediate step: Toy Type 1 full dataset (V2)
- [x] Fixed the GT loader (polygon + box rows) and moved the shared code into `vision/common.py` and
      `vision/evaluation.py`.
- [x] Re-ran V1 evaluation → `v1_49imgs/custom_test_eval_fixed/`: **sorting precision 95.7% @ 0.85**,
      recall 91.7%, rejection 8.3%, 0 FP on empty frames. Baseline → `results_baseline_fixed/`.
- [x] Scripts take CLI arguments (`--run-name`, `--run-dir`, `--dataset`, `--out-dir`) and refuse to
      overwrite protected or existing folders.
- [x] `vision/auto_label.py` → `auto_labels_v1/`: 544 frames, 998 boxes, split by video
      (train 289 / valid 92 / test 163). 223 frames are high priority (48 with no detection, 175 with
      a box below 0.85).
- [ ] Upload each split folder of `auto_labels_v1/` to the **matching** Roboflow split, using the
      boxes as pre-annotations. Review every image, starting from `review_queue.csv`: fix boxes, delete
      false positives, add missed toys, and apply the occlusion rule (≥ 50–60% visible).
- [ ] Export `dataset_v2` (640x640) with the **same video-level split** (train vid00–16, valid vid17–20,
      test vid21–23). Before training, check that no `vidNN` appears in two splits.
- [ ] Train `v2_full_dataset` (YOLO11n; compare against YOLO11s if time allows; Colab T4 is fine).
- [ ] Evaluate V2 against V1 against the baseline. Accept V2 if sorting precision at conf ≥ 0.85 is
      > 90–95%, FP on empty frames is 0, and the rejection rate is acceptable.

## 🔜 Upcoming phases

### Phase 3: More toy classes
- [ ] Record Kapla planks and any other target toys at the **final camera mount height** (≥ 35–45 cm).
      Include mixed-class scenes and empty frames.
- [ ] Extract → label (bootstrap with the current model where it helps) → multi-class `dataset_v3`
      with a video-level split for each class.
- [ ] Multi-class retraining, then a per-class threshold sweep. Per-class thresholds are allowed if one
      shared 0.85 does not meet the precision target.

### Phase 4: Live RGB-D perception and 3D localization
- [ ] `live_detect.py`: `pyrealsense2` pipeline, `rs.align(color)`, YOLO11 inference, SORT/UNSORTED
      overlay.
- [ ] Depth sampling at the box center (median of non-zero values in a window), with invalid-depth
      handling.
- [ ] Pinhole deprojection with `rs2_deproject_pixel_to_point` → `(X, Y, Z)` in the camera frame.
- [ ] Validate against a tape-measured ground truth at several distances and positions. Report the
      error in mm.
- [ ] Choose the depth resolution and mount height that satisfy Min-Z (about 30 cm at 848x480).
- [ ] Profile FPS on the Jetson or Raspberry Pi. Consider ONNX/TensorRT export of `best.pt`.

### Phase 5: Manipulator integration
- [ ] Camera → arm-base extrinsic calibration (`T_base_cam`).
- [ ] Define the interface message (class, conf, decision, XYZ) and the transport to the controller
      (ROS 2 or serial to the ESP32).
- [ ] Pick-and-place state machine: target selection → grasp → verify → drop in a class bin or the
      UNSORTED bin.
- [ ] End-to-end trials: sorting precision, rejection rate, grasp success rate, and cycle time.

### Phase 6: Final report
- [ ] Before/after tables, threshold trade-off plots, 3D localization error, end-to-end trial results.

## Software MVP (simulation only)

- [x] Offline mission simulation with class routing, rejection, repeated observation, verified simulated
      placements and bounded faults.
- [x] Local model interface, class-aware evaluation, replay, camera adapter, transform fitting, tape
      detection, sampled joint loads and recovery checks.
- [x] TS2 controller with link recovery, heartbeat, staged arm frames and an independent stop timer. ARM
      stays locked.
- [x] Identity by floor position, measured visible fraction, tilted camera support, grasp size and
      orientation, final approach below the depth range.
- [ ] Obtain private assets and QD001 libraries, measure and validate each physical subsystem, then
      implement gated hardware execution. Follow [remaining work](REMAINING_TASKS.md).
