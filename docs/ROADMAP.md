# Roadmap

Status as of 2026-12-30.

## ✅ Completed
- [x] D435i firmware recovery and update to 5.17.3.10 (SDK v2.59.2).
- [x] Recorded 24 `.db3` bags of Toy Type 1 (building blocks: single, grouped, empty background) →
      `data/depth_camera_record/`.
- [x] `check_topics.py`: listed the color and depth topics in the bags.
- [x] `extract_frames.py`: direct SQLite + `rosbags` extraction, every 2nd frame, Laplacian blur filter.
- [x] Manual cleaning: hand frames removed → about 593 frames in `data/extracted_images/`.
- [x] `dataset_v1`: 49 images labeled in Roboflow (polygons, class `Lego tile`), video-level split
      26 / 8 / 15.
- [x] Baseline: COCO `yolo11n.pt` zero-shot → `experiments/results_baseline/` (toy mAP 0, 11 FP on empty frames).
- [x] V1 fine-tuning, `experiments/runs/v1_49imgs/` (80 epochs): validation mAP@50 0.867,
      test mAP@50 0.985 (Ultralytics `val`).
- [x] Evaluation suite (`eval_only.py`): threshold sweep, trade-off plot, SORT/UNSORTED visualizations.
- [x] `vision/README_RESULTS.md` (English) and `docs/course/README_RESULTS_HEBREW.md` (local only).

## ▶ Next immediate step: 2-class MVP dataset (Lego tiles + cubes)
- [x] Recorded 34 more bags on 2026-12-15: cubes (vid24–40), Lego + cubes (vid41–55), empty (vid56–57).
- [x] Reorganized the project: inputs under `data/`, outputs under `experiments/`. Recordings in
      `data/depth_camera_record/<session>/`; global `vidNN` numbering kept stable.
- [x] Video-level split for vid24–57 in `VIDEO_SPLITS` (valid/test spread across each session).
- [x] Extracted the new sessions with `--blur-threshold 25` → `data/extracted_images_2026-12-15/`:
      3,055 frames (cubes 1,506 · mixed 1,521 · empty 28; ≈ 2,012 train / 420 valid / 623 test).
- [x] Second blur pass on the saved JPEGs: kept Laplacian variance ≥ 40, but at least the 10
      sharpest frames of every video → 1,274 frames kept (≈ 878 train / 107 valid / 289 test);
      1,756 moved to `data/nonsense/blur_2026-12-15/` (not deleted, can be rescued). A global score
      cannot separate blur well on plain floors, and frames with hands score high, so a manual pass
      is still needed.
- [x] Manual cleaning of the remaining frames (hands, blur): 1,274 → 1,072.
- [x] Rescued 761 good frames from `data/nonsense/blur_2026-12-15/` with `vision/review_frames.py`
      → 1,833 clean frames (≈ 1,254 train / 249 valid / 330 test).
- [x] `vision/pick_seed.py` → `data/seed_2026-12-24/`: 67 frames (55 train / 12 valid) to label by hand.
- [x] Seed frames labeled in Roboflow; version 2 exported → `data/datasets/dataset_seed_2cls/`
      (116 images: 81 / 20 / 15; boxes Lego 145, cube 138). `check_splits.py`: OK.
- [x] Helper model `seed_2cls_helper` (Colab T4) → `experiments/runs/seed_2cls_helper/`:
      val mAP@50 0.935 (both classes), P 0.89, R 0.89.
- [x] `auto_label.py` with the helper → `data/auto_labels/auto_labels_2026-12-15/`: 1,766 frames,
      ~8,600 boxes (1,199 train / 237 valid / 330 test), 763 high-priority. Typical errors: hands
      labeled `Lego tile`, missed toys at the back, duplicate boxes in crowded scenes.
- [ ] Upload `auto_labels_2026-12-15` per split (folder + `data.yaml`) to Roboflow. **Do this from
      the first computer** (the only one with the folder); after that, review works from anywhere.
- Local data only on the first computer (as of 2026-12-29): recordings (48 GB), all extracted frames,
  `auto_labels_*`, `seed_2026-12-24`, the Roboflow exports, and the runs `v1_49imgs` and
  `seed_2cls_helper` (helper weights are needed to pre-label future sessions).
- [x] 2026-12-30: test and valid batches reviewed in Roboflow (reported by the user).
- [x] 2026-12-30: tagged the high-priority train frames `review-high` in Roboflow (619 images:
      610 of the 611 from `review_queue.csv` plus 9 extra vid55 frames; `vid03_frame0025.jpg` is
      not in Roboflow). Filter the Dataset view by this tag to review them.
- [x] 2027-01-01: `review-high` train frames reviewed and fixed in Roboflow (reported by the user).
- Decision 2027-01-01 (MVP deadline): no new recording or labeling sessions before the MVP.
      Next: fix the evaluation code (step 2), then train on our own data (step 3).
- [x] 2027-01-01: step 2, evaluation rewritten class-aware (`vision/sorting_metrics.py`,
      `summary.md` report, `compare_runs.py`). Old `custom_test_eval*` folders are class-agnostic.
      Checked on `seed_2cls_helper` (`eval_class_aware_2027-01-01`): precision 100%, recall 91.7%.
- [x] 2027-01-01: `dataset_v2` = Roboflow version 3 (Auto-Orient only, 1280x720, no augmentation),
      in `data/datasets/dataset_v2/` on the first computer; `check_splits.py` OK. train 1,568 / valid 349 /
      test 505 images; boxes Lego 2,407/446/1,149, cube 3,779/672/1,384; 102 empty frames. The zip is
      also in the team's shared Google Drive folder `project` (`dataset_v2.zip`).
- [x] 2027-01-01: trained `v2_ours_only` on Colab (yolo11n, 100 epochs, patience 20, imgsz 640,
      batch 16, same augmentation as `train_and_eval.py`). Run zip: `v2_ours_only.zip` in My Drive (if it
      is missing there, the Colab session ended before it was saved: train again).
- [ ] Next: download the run into `experiments/runs/v2_ours_only/`, then evaluate:
      `vision/eval_only.py --run-dir experiments/runs/v2_ours_only --eval-name custom_test_eval
      --dataset data/datasets/dataset_v2` and read `summary.md`. Then the square_pick A/B run.
- External datasets (Roboflow Universe), to be added to **train only**, after a baseline run on
      our data; keep one only if precision on our test set does not drop:
  - `yolo-rrhld/square_pick` (421 images, 5 colors of plain plastic cubes, labels look complete):
    chosen by the team as close to our cubes. Map every color class to `cube`.
  - Later, needs re-labeling: `autonomous-object-picking-robot/colored-blocks` (711 images, same
    foam dice on a wooden floor; only red/green/blue are boxed, yellow/orange cubes are unlabeled).
    Import as its own tagged batch, pre-label with our model, review every image.
  - Rejected: `duplo-model`/`duplo2` (pasted fake scenes), `jakub-slof/red-green-blue-cube-detection`
    (207 small web images, low value), dice sets (pip-number classes), wooden block sets.
    No public dataset of large Mega Bloks-style bricks was found.
- (order used) Review in Roboflow, in this order: test + valid (old and new) exactly → train high-priority
      (`review_queue.csv`) → skim the rest of train. Boxes only (no polygons): Ultralytics detection
      trains on boxes.
- [x] Uploaded `data/auto_labels/auto_labels_v1/` (old Lego frames, boxes) to the matching Roboflow
      splits, replacing the unlabeled copies; class `cube` added. Review still to do.
- [ ] Label a seed set (~50–60) of cube/mixed frames by hand (both classes), train a quick 2-class
      helper model, auto-label the remaining new frames and review them in Roboflow.
      Code still needed: seed-set picker, multi-folder `auto_label.py`, dataset split checker.
- [ ] More recording sessions (other rooms/lighting): after the MVP.

### Earlier V2 steps (Lego only)
- [x] Fixed the GT loader (polygon + box rows) and moved the shared code into `vision/common.py` and
      `vision/evaluation.py`.
- [x] Re-ran V1 evaluation → `v1_49imgs/custom_test_eval_fixed/`: **sorting precision 95.7% @ 0.85**,
      recall 91.7%, rejection 8.3%, 0 FP on empty frames. Baseline → `experiments/results_baseline_fixed/`.
- [x] Scripts take CLI arguments (`--run-name`, `--run-dir`, `--dataset`, `--out-dir`) and refuse to
      overwrite protected or existing folders.
- [x] `vision/auto_label.py` → `data/auto_labels/auto_labels_v1/`: 544 frames, 998 boxes, split by video
      (train 289 / valid 92 / test 163). 223 frames are high priority (48 with no detection, 175 with
      a box below 0.85).
- [ ] Upload each split folder of `data/auto_labels/auto_labels_v1/` to the **matching** Roboflow split, using the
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
