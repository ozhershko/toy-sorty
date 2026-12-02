"""Test-set evaluation suite for a fine-tuned toy detector (Reject Option analysis)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from ultralytics import YOLO  # noqa: E402

from common import (  # noqa: E402
    SORT_THRESHOLD,
    UNSORTED_MIN_THRESHOLD,
    assert_safe_output,
    greedy_match,
    list_images,
    load_yolo_gt,
)

PREDICT_CONF_FLOOR = 0.05
SWEEP_THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)


def _predict_all(model: YOLO, images_dir: Path, labels_dir: Path) -> tuple[list[dict], int]:
    """Run the model once on every test image at a low confidence floor and cache the results."""
    image_paths = list_images(images_dir)
    if image_paths:
        model.predict(source=cv2.imread(str(image_paths[0])), verbose=False)  # warm-up
    cached: list[dict] = []
    total_gt = 0
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        img_h, img_w = img.shape[:2]
        gt_boxes = load_yolo_gt(labels_dir / f"{img_path.stem}.txt", img_w, img_h)
        total_gt += len(gt_boxes)

        t0 = time.perf_counter()
        res = model.predict(source=img, conf=PREDICT_CONF_FLOOR, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        cached.append(
            {
                "image": img_path.name,
                "img_bgr": img,
                "gt_boxes": gt_boxes,
                "pred_boxes": res.boxes.xyxy.cpu().numpy().tolist(),
                "pred_confs": res.boxes.conf.cpu().numpy().tolist(),
                "inference_ms": elapsed_ms,
            }
        )
    return cached, total_gt


def _threshold_sweep(cached: list[dict], total_gt: int) -> pd.DataFrame:
    """Compute sorting precision / recall / rejection rate for each confidence threshold."""
    rows = []
    for conf_th in SWEEP_THRESHOLDS:
        tp = fp = fn = fp_on_empty = 0
        for item in cached:
            kept = sorted(
                (
                    (b, c)
                    for b, c in zip(item["pred_boxes"], item["pred_confs"])
                    if c >= conf_th
                ),
                key=lambda bc: bc[1],
                reverse=True,
            )
            gt_boxes = item["gt_boxes"]
            if not gt_boxes:
                fp += len(kept)
                fp_on_empty += len(kept)
                continue
            is_tp, _ = greedy_match([b for b, _ in kept], gt_boxes)
            n_tp = sum(is_tp)
            tp += n_tp
            fp += len(is_tp) - n_tp
            fn += len(gt_boxes) - n_tp

        rows.append(
            {
                "conf_threshold": float(conf_th),
                "true_positives_sorted": tp,
                "false_positives": fp,
                "false_negatives_unsorted": fn,
                "sorting_precision": round(tp / (tp + fp), 4) if (tp + fp) else 1.0,
                "recall": round(tp / total_gt, 4) if total_gt else 0.0,
                "rejection_rate_unsorted_pct": round(100.0 * fn / total_gt, 2) if total_gt else 0.0,
                "fp_on_empty_frames": fp_on_empty,
            }
        )
    return pd.DataFrame(rows)


def _save_annotated(cached: list[dict], annotated_dir: Path) -> pd.DataFrame:
    """Draw GT (blue), SORT (green) and UNSORTED (orange) boxes; return the per-image table."""
    rows = []
    for item in cached:
        vis = item["img_bgr"].copy()
        for gx1, gy1, gx2, gy2 in item["gt_boxes"]:
            cv2.rectangle(vis, (int(gx1), int(gy1)), (int(gx2), int(gy2)), (255, 0, 0), 2)

        accepted = rejected = 0
        for (px1, py1, px2, py2), conf in zip(item["pred_boxes"], item["pred_confs"]):
            if conf >= SORT_THRESHOLD:
                accepted += 1
                color, tag = (0, 200, 0), f"SORT {conf:.2f}"
            elif conf >= UNSORTED_MIN_THRESHOLD:
                rejected += 1
                color, tag = (0, 165, 255), f"UNSORTED {conf:.2f}"
            else:
                continue
            cv2.rectangle(vis, (int(px1), int(py1)), (int(px2), int(py2)), color, 2)
            cv2.putText(
                vis, tag, (int(px1), max(15, int(py1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2
            )

        cv2.imwrite(str(annotated_dir / item["image"]), vis)
        rows.append(
            {
                "image": item["image"],
                "gt_toys": len(item["gt_boxes"]),
                "accepted_for_sorting_ge_085": accepted,
                "sent_to_unsorted_025_to_085": rejected,
                "inference_ms": round(item["inference_ms"], 2),
            }
        )
    return pd.DataFrame(rows)


def _plot_tradeoff(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot sorting precision and rejection rate against the confidence threshold."""
    plt.figure(figsize=(8, 5))
    plt.plot(
        sweep_df["conf_threshold"],
        sweep_df["sorting_precision"] * 100.0,
        marker="o",
        label="Sorting Precision (%)",
    )
    plt.plot(
        sweep_df["conf_threshold"],
        sweep_df["rejection_rate_unsorted_pct"],
        marker="s",
        label="Rejection Rate -> Unsorted Bin (%)",
    )
    plt.axvline(
        SORT_THRESHOLD, color="red", linestyle="--", label=f"Target Threshold ({SORT_THRESHOLD})"
    )
    plt.xlabel("Confidence Threshold")
    plt.ylabel("Percentage (%)")
    plt.title("Sorting Precision vs. Rejection Rate Across Confidence Thresholds")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _comparison_table(finetuned: dict, baseline: dict) -> pd.DataFrame:
    """Build the before-vs-after fine-tuning comparison table."""
    rows = [
        ("Exact Toy Class mAP@50", baseline["exact_toy_class_mAP50"], finetuned["mAP50"]),
        ("Exact Toy Class Precision", baseline["exact_toy_class_precision"], finetuned["overall_precision"]),
        ("Exact Toy Class Recall", baseline["exact_toy_class_recall"], finetuned["overall_recall"]),
        ("Sorting Precision at Conf >= 0.85", 0.0, finetuned["at_threshold_085_sorting_precision"]),
        ("Recall at Conf >= 0.85", 0.0, finetuned["at_threshold_085_recall"]),
        ("False Positives on Empty Frames", baseline["false_positives_on_empty_frames"], finetuned["at_threshold_085_fp_on_empty"]),
        ("Avg Inference Time (ms/image)", baseline["avg_inference_time_ms"], finetuned["avg_inference_time_ms"]),
    ]
    return pd.DataFrame(
        rows, columns=["Metric", "Before_FineTuning_Baseline", "After_FineTuning"]
    )


def evaluate_on_test(
    weights: Path,
    data_yaml: Path,
    images_dir: Path,
    labels_dir: Path,
    eval_dir: Path,
    baseline_json: Path | None,
    model_label: str,
) -> dict:
    """Run the full test-set evaluation suite and write all tables and plots into ``eval_dir``."""
    if not weights.exists():
        raise FileNotFoundError(f"Could not find trained weights at: {weights}")
    assert_safe_output(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=False)
    annotated_dir = eval_dir / "annotated_test_images"
    annotated_dir.mkdir()

    model = YOLO(str(weights))

    # 1. Official Ultralytics metrics (handles polygon labels natively).
    val_metrics = model.val(
        data=str(data_yaml),
        split="test",
        project=str(eval_dir),
        name="ultralytics_val",
        exist_ok=True,
        plots=True,
    )

    # 2. Custom Reject Option analysis.
    cached, total_gt = _predict_all(model, images_dir, labels_dir)
    sweep_df = _threshold_sweep(cached, total_gt)
    sweep_df.to_csv(eval_dir / "test_threshold_sweep.csv", index=False)
    _save_annotated(cached, annotated_dir).to_csv(eval_dir / "test_per_image_at_085.csv", index=False)
    _plot_tradeoff(sweep_df, eval_dir / "threshold_tradeoff.png")

    row = sweep_df[np.isclose(sweep_df["conf_threshold"], SORT_THRESHOLD)].iloc[0]
    summary = {
        "model": model_label,
        "weights": str(weights),
        "test_images": len(cached),
        "test_gt_toys": total_gt,
        "mAP50": round(float(val_metrics.box.map50), 4),
        "mAP50_95": round(float(val_metrics.box.map), 4),
        "overall_precision": round(float(val_metrics.box.mp), 4),
        "overall_recall": round(float(val_metrics.box.mr), 4),
        "at_threshold_085_sorting_precision": float(row["sorting_precision"]),
        "at_threshold_085_recall": float(row["recall"]),
        "at_threshold_085_rejection_rate_pct": float(row["rejection_rate_unsorted_pct"]),
        "at_threshold_085_fp_on_empty": int(row["fp_on_empty_frames"]),
        "avg_inference_time_ms": round(float(np.mean([c["inference_ms"] for c in cached])), 2),
    }
    (eval_dir / "finetuned_summary.json").write_text(json.dumps(summary, indent=2))

    if baseline_json is not None and baseline_json.exists():
        baseline = json.loads(baseline_json.read_text())
        _comparison_table(summary, baseline).to_csv(
            eval_dir / "before_vs_after_comparison.csv", index=False
        )

    print("\n=== FINE-TUNED EVALUATION SUMMARY ===")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print(f"\nAll tables and plots saved to: {eval_dir}")
    return summary
