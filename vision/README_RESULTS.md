# Detailed Guide to Understanding Baseline and Fine-Tuning Results (YOLO11)

> **Correction (2026-12-02):** the original scripts parsed the polygon labels of `dataset_v1` as
> `xc yc w h`, which made the custom metrics in `v1_49imgs/custom_test_eval/` and the class-agnostic
> baseline numbers invalid. Use the corrected outputs instead:
> `experiments/runs/v1_49imgs/custom_test_eval_fixed/` and `experiments/results_baseline_fixed/`
> (same file names and columns as described below). Those folders also add `at_threshold_085_recall`.
> The fixed baseline warms up the model first, so `avg_inference_time_ms` is about 60 ms instead of about 500 ms.

This document explains all the files, tables (CSV/JSON), and plots generated across both evaluation runs:

1. **`experiments/results_baseline/`** – Performance evaluation of the raw, pre-trained YOLO model (before fine-tuning on our custom toy dataset).
2. **`experiments/runs/v1_49imgs/`** – Training logs and test evaluation results after fine-tuning the model on our custom dataset.

---

## Core Concepts to Know Before Reading the Tables

* **Ground Truth (GT):** The true labels—the bounding boxes you manually annotated in Roboflow representing the actual toys present in the image.
* **Prediction:** The bounding box predicted by the model where it believes a toy is located, accompanied by a **Confidence Score** between `0` and `1` (e.g., `0.92` means the model is 92% confident a toy is present).
* **IoU (Intersection over Union):** A metric measuring how closely the predicted box overlaps with your Ground Truth box. Under the standard benchmark (`IoU >= 0.50`), an overlap of at least 50% counts as a correct localization.
* **The Four Detection Outcomes:**
  * **True Positive (TP):** A toy is actually present, and the model correctly detects it (routed for sorting).
  * **False Positive (FP):** The model predicts a toy where none exists (e.g., on an empty table or a duplicate box)—**a critical error**, as the gripper would attempt to grasp empty air or the wrong object.
  * **False Negative (FN):** An actual toy is present in the image, but the model misses it (or its confidence falls below our `0.85` threshold, safely routing it to the `Unsorted` bin).
* **Precision (Sorting Precision):** Out of all detections where the model claimed "I found a toy," the percentage that were actually correct ($\frac{TP}{TP + FP}$). In our project, we prioritize **Precision > 90%** to prevent misclassifying toys into the wrong bin.
* **Recall:** Out of all actual toys placed on the table, the percentage the model successfully detected ($\frac{TP}{TP + FN}$).
* **$\text{mAP@50}$ (Mean Average Precision at IoU=0.50):** The primary academic benchmark summarizing object detection quality (ranging from `0` to `1`, or 0% to 100%). It balances Precision and Recall across all confidence thresholds.
* **$\text{mAP@50-95}$:** A stricter metric measuring not only whether the model found the toy, but how tightly the bounding box aligns with the toy's exact edges (averaged across IoU thresholds from 50% to 95%).

---

## Part A: `experiments/results_baseline/` Directory (Before Fine-Tuning)

Here, we ran the out-of-the-box `yolo11n.pt` model (pre-trained on 80 general COCO categories such as person, chair, book, bottle, and teddy bear—which has never seen our specific building blocks).

### 1. `baseline_summary.json` (Numerical Summary for Reporting)
* `test_images_total`: Total number of test images evaluated (15 images).
* `empty_background_images`: Number of test images containing only an empty table/background with no toys.
* `total_ground_truth_toys`: Total count of annotated Ground Truth toys across all test images.
* `exact_toy_class_precision / recall / mAP50`: **The true baseline metrics for our specific toy class—all `0.0`**, because the pre-trained model does not recognize our custom toy category and cannot classify it.
* `total_raw_predictions`: Total number of bounding boxes predicted by the raw model (misclassifying toys as "book," "suitcase," "remote," etc.).
* `class_agnostic_localized_hits_iou50`: A class-blind localization metric—how many times a predicted box physically overlapped with an actual toy (`IoU >= 0.50`), even though it assigned the wrong COCO label (e.g., `remote` or `cake`). This demonstrates that YOLO notices a prominent object on the table, even though it doesn't know *what* it is.
* `false_positives_on_empty_frames`: Number of times the raw model hallucinated objects in frames where the table was completely empty.
* `avg_inference_time_ms`: Average processing time per image in milliseconds (~65–80 ms on your CPU, corresponding to ~13–15 frames per second).

### 2. `baseline_per_image.csv` (Image-Level Breakdown)
* `image`: Image filename.
* `gt_objects`: Number of actual toys present in that image.
* `raw_predictions`: Number of objects detected by the raw model in that image.
* `agnostic_localized_hits`: How many of those predictions physically overlapped with an actual toy.
* `predicted_classes`: The incorrect COCO class names assigned to the toys (e.g., `suitcase`, `book`, or `stop sign` triggered by red blocks).
* `inference_ms`: Processing time for that specific image in milliseconds.

### 3. `baseline_detections.csv` (Box-Level Breakdown)
* `image`: Image filename.
* `predicted_coco_class`: The incorrect COCO category predicted by the model.
* `confidence`: How confident the model was in its incorrect prediction.
* `best_iou_with_gt`: Overlap ratio (`0` to `1`) between this predicted box and the nearest Ground Truth toy.
* `localized_object_iou50`: `True` if the box overlapped with an actual toy (`IoU >= 0.50`), or `False` if it was a background hallucination.

---

## Part B: `experiments/runs/v1_49imgs/` Directory (After Fine-Tuning)

### 1. Files in the Main Training Directory
* **`weights/best.pt`**: The trained model weights ("brain") saved at the epoch with the highest validation performance. We will use this file for auto-labeling the remaining dataset and eventually on the robot.
* **`results.csv` and `results.png`**: Epoch-by-epoch logs across all 80 training epochs.
  * **`loss` columns** (`train/box_loss`, `train/cls_loss`, `train/dfl_loss` and their `val` counterparts): Measure the model's prediction error. As these curves trend downward over epochs, the model is learning effectively.
  * **`metrics` columns** (`precision`, `recall`, `mAP50`, `mAP50-95`): Measure detection accuracy on the validation split. As they climb toward `1.0`, the model becomes more accurate (your model reached `mAP50 = 0.866`, a strong result for only 49 training images).
* **`confusion_matrix.png`**: A matrix showing how many actual toys were correctly identified as toys (top-left cell) versus missed detections (`background` row) and false alarms on empty background (`background` column).

---

## Part C: `custom_test_eval/` Directory (Evaluating the Fine-Tuned Model on the Test Set)

Here, we evaluated `best.pt` on the 15 unseen test images and analyzed our confidence-based **Reject Option** (routing low-confidence detections to an `Unsorted` bin).

### 1. `before_vs_after_comparison.csv` (Direct Before-vs-After Comparison)
A ready-to-use table for your final report/presentation comparing metrics side by side:
* `Exact Toy Class mAP@50`: Jumps from `0.0` (before) to your new score (after).
* `Sorting Precision at Conf >= 0.85`: Actual sorting precision when the robot only sorts toys with $\ge 85\%$ model confidence.
* `False Positives on Empty Frames`: Compares how many false alarms occurred on empty tables before versus after fine-tuning (target is `0`).

### 2. `test_threshold_sweep.csv` and `threshold_tradeoff.png` (Confidence Threshold Analysis)
This table and plot show how the robot behaves across confidence thresholds from `0.10` to `0.95`:
* `conf_threshold`: The tested confidence threshold (our target operating point is `0.85`).
* `true_positives_sorted`: Number of actual toys that passed the threshold and were successfully sorted.
* `false_positives`: Number of sorting errors (detections passing the threshold that were not valid toys).
* `false_negatives_unsorted`: Number of actual toys whose confidence fell below the threshold and were safely routed to the `Unsorted` bin (rather than risking a sorting error).
* `sorting_precision`: Accuracy among all items the robot decided to sort ($\frac{TP}{TP + FP}$).
* `recall`: Percentage of all toys on the table that were actively sorted.
* `rejection_rate_unsorted_pct`: **Rejection Rate**—the percentage of toys sent to the `Unsorted` bin at that threshold. In `threshold_tradeoff.png`, you can see the operational trade-off: as the threshold moves right, the blue curve (`Sorting Precision`) rises toward 100%, while the orange curve (`Rejection Rate`) also increases. The dashed red line marks our target threshold of `0.85`.
* `fp_on_empty_frames`: Number of false alarms triggered on empty frames at that threshold.

### 3. `test_per_image_at_085.csv` and `annotated_test_images/` Directory
* `gt_toys`: Number of actual toys in the image.
* `accepted_for_sorting_ge_085`: Number of toys scoring $\ge 0.85$ (drawn in **green** as `SORT` inside `annotated_test_images/`).
* `sent_to_unsorted_025_to_085`: Number of toys detected with moderate confidence between `0.25` and `0.85` (drawn in **orange** as `UNSORTED`).
* *(The **blue** boxes drawn on the images represent your original Ground Truth annotations for visual comparison).*