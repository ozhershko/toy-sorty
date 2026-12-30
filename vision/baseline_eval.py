"""Benchmark the COCO-pretrained YOLO11n (no fine-tuning) on the toy test split.

Example:
    python vision/baseline_eval.py --out-dir experiments/results_baseline_<tag>
"""

from __future__ import annotations

import argparse
import json
import time

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

from common import assert_safe_output, greedy_match, list_images, load_yolo_gt, resolve

CONF_THRESHOLD = 0.25


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--out-dir", required=True, help="New output folder (must not be results_baseline)")
    parser.add_argument("--dataset", default="data/datasets/dataset_v1")
    parser.add_argument("--model", default="experiments/pretrained/yolo11n.pt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset = resolve(args.dataset)
    images_dir, labels_dir = dataset / "test" / "images", dataset / "test" / "labels"
    out_dir = resolve(args.out_dir)
    assert_safe_output(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir = out_dir / "annotated_images"
    annotated_dir.mkdir()

    model = YOLO(str(resolve(args.model)))
    image_paths = list_images(images_dir)
    if image_paths:
        model.predict(source=cv2.imread(str(image_paths[0])), verbose=False)  # warm-up

    per_image_rows, detection_rows, times_ms = [], [], []
    total_gt = total_preds = total_hits = empty_images = fp_on_empty = 0

    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        img_h, img_w = img.shape[:2]
        gt_boxes = load_yolo_gt(labels_dir / f"{img_path.stem}.txt", img_w, img_h)
        total_gt += len(gt_boxes)

        t0 = time.perf_counter()
        res = model.predict(source=img, conf=CONF_THRESHOLD, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(elapsed_ms)
        cv2.imwrite(str(annotated_dir / img_path.name), res.plot())

        order = np.argsort(-res.boxes.conf.cpu().numpy())
        pred_boxes = res.boxes.xyxy.cpu().numpy()[order].tolist()
        pred_confs = res.boxes.conf.cpu().numpy()[order].tolist()
        pred_names = [model.names[int(c)] for c in res.boxes.cls.cpu().numpy()[order]]

        total_preds += len(pred_boxes)
        if not gt_boxes:
            empty_images += 1
            fp_on_empty += len(pred_boxes)

        # Class-agnostic localization: did a (wrongly-labeled) COCO box land on a toy?
        is_hit, best_ious = greedy_match(pred_boxes, gt_boxes)
        total_hits += sum(is_hit)
        for name, conf, iou, hit in zip(pred_names, pred_confs, best_ious, is_hit):
            detection_rows.append(
                {
                    "image": img_path.name,
                    "predicted_coco_class": name,
                    "confidence": round(conf, 4),
                    "best_iou_with_gt": round(iou, 4),
                    "localized_object_iou50": hit,
                }
            )
        per_image_rows.append(
            {
                "image": img_path.name,
                "gt_objects": len(gt_boxes),
                "raw_predictions": len(pred_boxes),
                "agnostic_localized_hits": sum(is_hit),
                "predicted_classes": ", ".join(pred_names) or "none",
                "inference_ms": round(elapsed_ms, 2),
            }
        )

    summary = {
        "model": f"{args.model} (Pretrained COCO - Zero Fine-Tuning)",
        "test_images_total": len(image_paths),
        "empty_background_images": empty_images,
        "total_ground_truth_toys": total_gt,
        "exact_toy_class_precision": 0.0,
        "exact_toy_class_recall": 0.0,
        "exact_toy_class_mAP50": 0.0,
        "total_raw_predictions": total_preds,
        "class_agnostic_localized_hits_iou50": total_hits,
        "class_agnostic_precision": round(total_hits / total_preds, 4) if total_preds else 0.0,
        "class_agnostic_recall": round(total_hits / total_gt, 4) if total_gt else 0.0,
        "false_positives_on_empty_frames": fp_on_empty,
        "avg_inference_time_ms": round(float(np.mean(times_ms)), 2) if times_ms else 0.0,
    }

    pd.DataFrame(per_image_rows).to_csv(out_dir / "baseline_per_image.csv", index=False)
    pd.DataFrame(detection_rows).to_csv(out_dir / "baseline_detections.csv", index=False)
    (out_dir / "baseline_summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== BASELINE EVALUATION SUMMARY (BEFORE FINE-TUNING) ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nSaved CSVs, JSON, and annotated images to: {out_dir}")


if __name__ == "__main__":
    main()
