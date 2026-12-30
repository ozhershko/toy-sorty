# Local detector lifecycle

The checkout contains the prior scripts, helpers and result descriptions. The documented D435i bags, extracted frames, labels, V1 weights, baseline folders and fixed result runs are absent here. No new real dataset or score was produced. Keep all assets private. Use a separate Python 3.12 environment for model work, vetted platform wheels and a network-isolated local runtime. Disable integrations and automatic dependency installation. Exports may require additional platform tools, particularly pnnx for NCNN. Supply reviewed local tools in advance or skip that export.

```powershell
python -m pip install --only-binary=:all: -r requirements-vision.txt
$env:YOLO_AUTOINSTALL = "false"
$env:YOLO_OFFLINE = "true"
$env:YOLO_CONFIG_DIR = "$PWD\local\yolo"
```

## Capture and labels

For supervised **camera-only** capture, install a matching pyrealsense2 wheel or build approved by the team. Store local/capture.json with keys profile (versioned string), width, height, fps (supported integers) and serial_number (string). No robot connection is needed.

```powershell
python -m vision.capture local/capture.json board01 --count 1
python -m vision.capture local/capture.json scene01 --count 30
```

A new local/session folder holds numbered BGR previews and NPZ frames. Replay(Path("local/scene01")).capture() in vision.sources preserves capture times, frame IDs, aligned depth in metres and lens metadata. The first 30 frames are discarded so that exposure can settle (--warm-up). Validate capture latency and hardware timestamps separately before using live data for control. RGB-only NPZ supports detector tests. The mission needs depth.

The branch vision/recordings-reorg moves recordings and datasets under data/ and runs under experiments/, and assigns the 2026-12-15 videos to splits. Merge it before training and then use its paths in the commands below. vision/common.py is the only source for paths and splits.

For the original indexed set only, supply copies under depth_camera_record/ in the documented order. Run python vision/check_topics.py and, **only with extracted_images absent**, python vision/extract_frames.py. The historical extractor may overwrite matching names. It uses SQLite and rosbags offline. Never renumber existing videos. Keep a private source manifest and assign an entire recording to one split before extraction or augmentation. VIDEO_SPLITS in vision/common.py assigns every video to train, valid or test. For new IDs, extend that registry deliberately with disjoint groups and update tests before validation. Do not relabel a new recording as an old one.

Use a local labeling tool. Label at least 60% visible toys, include empty negatives and review false positives, uncertain labels and overlaps. Keep empty .txt files for negatives. Use normalized YOLO class xc yc width height or class x1 y1 ... xn yn polygons. Prefer one consistent training format. common.parse_yolo_row supports either for evaluation. Under dataset_v2 use train, valid and test, each with paired images and labels subdirectories and vidNN_frameNNNN names. Supply data.yaml with ordered names, nc, absolute local path and train, val and test entries resolving respectively to train/images, valid/images and test/images. Inspect YAML paths and remove remote download directives before any training.

## Train, compare, deploy

Use new names on every invocation. Supply trusted local starting weights and verify that the intended train/test folders are selected. Optional auto-labeling uses a separate new output and requires manual correction. Augment training only. Existing recipes use geometric and brightness changes. Keep untouched video groups for validation and test.

```powershell
python vision/auto_label.py --weights local/seed.pt --images extracted_images --out auto_labels_review01
python -m vision.lifecycle validate dataset_v2
python vision/train_and_eval.py --dataset dataset_v2 --model local/yolo11n.pt --run-name v2_local01 --epochs 80
$run = "runs/detect/runs_toy_sorter/v2_local01"
python vision/eval_only.py --dataset dataset_v2 --run-dir $run --eval-name review01
python -m vision.lifecycle evaluate dataset_v2 --weights "$run/weights/best.pt" --split valid --out local/validation01
python -m vision.lifecycle evaluate dataset_v2 --weights "$run/weights/best.pt" --out local/pt01
python -m vision.lifecycle export dataset_v2 --weights "$run/weights/best.pt" --format onnx --out local/export01
python -m vision.lifecycle evaluate dataset_v2 --weights local/export01/best.onnx --format onnx --out local/pi01 --device cpu --size 640
```

The prior custom threshold sweep is class-agnostic. Keep it unchanged. Use the official validation confusion matrices and the new class_metrics.json separately. Rows are true class plus background, columns predicted class plus rejected/missed. Predictions above or equal to the threshold are matched in descending confidence to unmatched truth at IoU ≥ 0.5. Wrong classes are off-diagonal. Per-class precision, recall and rejected-or-missed fraction can be undefined for zero denominators. Choose thresholds on validation data and freeze before held-out evaluation. Keep 0.25/0.85 as historical defaults. Only custom_test_eval_fixed and results_baseline_fixed corrected the original polygon issue.

LocalYOLO accepts a local pt, onnx or NCNN directory, an ordered class list and inference floor. Specify image size and device in model settings. Validate class order. model.resize must match the training images: dataset_v1 was exported stretched to 640x640, so use stretch. Use letterbox only for a model trained that way, and choose the thresholds again after any change. lifecycle takes the same choice as --resize and records it. vision.perception adds identity and the visible fraction, which stays unknown for a class without a measured footprint. Do not enable grasps from detector confidence alone.

For the Pi, compare identical inputs and decisions after [export](https://docs.ultralytics.com/modes/export/). Optionally repeat with ncnn and the exported best_ncnn_model directory. Record package versions, model checksum, CPU threads, warm predict p50/p95, frame age end to end, memory, temperature and sustained throttling. Select the backend by measured accuracy and latency. See the [Pi guide](https://docs.ultralytics.com/guides/raspberry-pi/) and [prediction API](https://docs.ultralytics.com/modes/predict/).
