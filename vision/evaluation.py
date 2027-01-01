"""Test-set evaluation of a fine-tuned toy detector: class-aware sorting metrics + report.

Run once after training (``train_and_eval.py`` calls it; ``eval_only.py`` re-runs it). The model
predicts every test image once; ``sorting_metrics.py`` then judges what the robot would do at each
confidence threshold. Open ``summary.md`` in the output folder first.
"""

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
    list_images,
    load_yolo_labels,
    read_class_names,
)
from sorting_metrics import (  # noqa: E402
    ImageRecord,
    compute_metrics,
    judge_image,
    summary_markdown,
    sweep_row,
)

PREDICT_CONF_FLOOR = 0.05
SWEEP_THRESHOLDS = np.round(np.arange(0.10, 0.96, 0.05), 2)

# BGR colors of the annotated images.
COLOR_TRUTH = (255, 0, 0)  # blue
COLOR_OUTCOME = {
    "correct": (0, 200, 0),  # green
    "wrong_pile": (0, 0, 255),  # red
    "not_a_toy": (255, 0, 255),  # magenta
    "duplicate": (160, 160, 160),  # gray
}
COLOR_BELOW = (0, 165, 255)  # orange: detected, but below the sort threshold
COLOR_NOT_ACTED = (0, 255, 255)  # yellow frame around a real toy the robot leaves


def _predict_all(
    model: YOLO, images_dir: Path, labels_dir: Path
) -> tuple[list[ImageRecord], dict[str, np.ndarray]]:
    """Run the model once on every test image at a low confidence floor and cache the results."""
    image_paths = list_images(images_dir)
    if image_paths:
        model.predict(source=cv2.imread(str(image_paths[0])), verbose=False)  # warm-up
    records: list[ImageRecord] = []
    images: dict[str, np.ndarray] = {}
    for img_path in image_paths:
        img = cv2.imread(str(img_path))
        img_h, img_w = img.shape[:2]
        t0 = time.perf_counter()
        res = model.predict(source=img, conf=PREDICT_CONF_FLOOR, verbose=False)[0]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        preds = [
            (int(c), float(s), box)
            for c, s, box in zip(
                res.boxes.cls.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.xyxy.cpu().numpy().tolist(),
            )
        ]
        records.append(
            ImageRecord(
                name=img_path.name,
                width=img_w,
                height=img_h,
                truths=load_yolo_labels(labels_dir / f"{img_path.stem}.txt", img_w, img_h),
                preds=preds,
                inference_ms=elapsed_ms,
            )
        )
        images[img_path.name] = img
    return records, images


def _box(vis: np.ndarray, box: list[float], color: tuple, thick: int, text: str = "") -> None:
    x1, y1, x2, y2 = (int(v) for v in box)
    cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
    if text:
        cv2.putText(vis, text, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)


def _save_annotated(
    records: list[ImageRecord], images: dict[str, np.ndarray], names: list[str], out_dir: Path
) -> pd.DataFrame:
    """Draw every test image with outcome colors at the sort threshold; return per-image rows."""
    rows = []
    for rec in records:
        res = judge_image(rec, SORT_THRESHOLD)
        vis = images[rec.name].copy()
        for (_, box), outcome in zip(rec.truths, res.truth_outcomes):
            _box(vis, box, COLOR_TRUTH, 1)
            if outcome == "not_acted":
                _box(vis, [box[0] - 4, box[1] - 4, box[2] + 4, box[3] + 4], COLOR_NOT_ACTED, 2)
        for cls, conf, box in rec.preds:
            if UNSORTED_MIN_THRESHOLD <= conf < SORT_THRESHOLD:
                _box(vis, box, COLOR_BELOW, 1, f"{names[cls]} {conf:.2f}")
        for cls, conf, box, outcome, _ in res.pred_outcomes:
            prefix = "WRONG PILE: " if outcome == "wrong_pile" else ""
            _box(vis, box, COLOR_OUTCOME[outcome], 2, f"{prefix}{names[cls]} {conf:.2f}")

        counts = {o: sum(p[3] == o for p in res.pred_outcomes) for o in COLOR_OUTCOME}
        act_error = counts["wrong_pile"] + counts["not_a_toy"] + counts["duplicate"] > 0
        cv2.imwrite(str(out_dir / (("ACT_ERROR_" if act_error else "") + rec.name)), vis)
        rows.append(
            {
                "image": rec.name,
                **{f"real_{n}": sum(t[0] == i for t in rec.truths) for i, n in enumerate(names)},
                **counts,
                "real_toys_not_acted": res.truth_outcomes.count("not_acted"),
                f"boxes_{UNSORTED_MIN_THRESHOLD}_to_{SORT_THRESHOLD}": sum(
                    UNSORTED_MIN_THRESHOLD <= p[1] < SORT_THRESHOLD for p in rec.preds
                ),
                "inference_ms": round(rec.inference_ms, 2),
            }
        )
    return pd.DataFrame(rows)


def _plot_tradeoff(sweep_df: pd.DataFrame, out_path: Path) -> None:
    """Plot sorting precision, wrong-pile rate and recall against the confidence threshold."""
    plt.figure(figsize=(8, 5))
    x = sweep_df["threshold"]
    plt.plot(x, sweep_df["sorting_precision"] * 100, marker="o", label="Sorting precision (%)")
    plt.plot(x, sweep_df["recall"] * 100, marker="s", label="Recall (%)")
    plt.plot(x, sweep_df["wrong_pile_rate"] * 100, marker="^", label="Wrong-pile rate (%)")
    plt.axvline(
        SORT_THRESHOLD, color="red", linestyle="--", label=f"Sort threshold ({SORT_THRESHOLD})"
    )
    plt.xlabel("Confidence threshold")
    plt.ylabel("Percentage (%)")
    plt.title("What the robot would do at each confidence threshold (test set)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def _comparison_table(summary: dict, baseline: dict) -> pd.DataFrame:
    """Before-vs-after table against the zero-shot COCO baseline (for the course report)."""
    m = summary["at_sort_threshold"]
    rows = [
        ("Exact Toy Class mAP@50", baseline["exact_toy_class_mAP50"], summary["mAP50"]),
        ("Sorting Precision at Conf >= 0.85 (class-aware)", 0.0, m["sorting_precision"]),
        ("Recall at Conf >= 0.85 (class-aware)", 0.0, m["recall"]),
        ("False Positives on Empty Frames", baseline["false_positives_on_empty_frames"],
         m["frames"]["false_alarm_frames"]),
        ("Avg Inference Time (ms/image)", baseline["avg_inference_time_ms"],
         summary["avg_inference_ms"]),
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=["Metric", "Before_FineTuning_Baseline", "After_FineTuning"])


def evaluate_on_test(
    weights: Path,
    data_yaml: Path,
    images_dir: Path,
    labels_dir: Path,
    eval_dir: Path,
    baseline_json: Path | None,
    model_label: str,
) -> dict:
    """Run the full test-set evaluation and write ``summary.md``, ``summary.json`` and details."""
    if not weights.exists():
        raise FileNotFoundError(f"Could not find trained weights at: {weights}")
    assert_safe_output(eval_dir)
    eval_dir.mkdir(parents=True, exist_ok=False)
    details = eval_dir / "details"
    annotated = eval_dir / "annotated_test_images"
    details.mkdir()
    annotated.mkdir()

    model = YOLO(str(weights))
    names = read_class_names(data_yaml)
    model_names = [model.names[i] for i in range(len(model.names))]
    if model_names != names:
        raise ValueError(f"Model classes {model_names} differ from dataset classes {names}")

    # 1. Ultralytics' own metrics (mAP), kept as secondary numbers.
    val = model.val(
        data=str(data_yaml),
        split="test",
        project=str(details),
        name="ultralytics_val",
        exist_ok=True,
        plots=True,
    )
    map50_per_class = {
        names[int(c)]: round(float(v), 4) for c, v in zip(val.box.ap_class_index, val.box.ap50)
    }

    # 2. Class-aware sorting metrics from one cached prediction pass.
    records, images = _predict_all(model, images_dir, labels_dir)
    sweep_df = pd.DataFrame(
        [sweep_row(compute_metrics(records, names, float(t)), names) for t in SWEEP_THRESHOLDS]
    )
    sweep_df.to_csv(details / "threshold_sweep.csv", index=False)
    _plot_tradeoff(sweep_df, details / "threshold_tradeoff.png")
    _save_annotated(records, images, names, annotated).to_csv(
        details / "per_image.csv", index=False
    )

    summary = {
        "model": model_label,
        "weights": str(weights),
        "classes": names,
        "at_sort_threshold": compute_metrics(records, names, SORT_THRESHOLD),
        "at_detect_threshold": compute_metrics(records, names, UNSORTED_MIN_THRESHOLD),
        "mAP50": round(float(val.box.map50), 4),
        "mAP50_95": round(float(val.box.map), 4),
        "mAP50_per_class": map50_per_class,
        "avg_inference_ms": round(float(np.mean([r.inference_ms for r in records])), 2),
    }
    (eval_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    (eval_dir / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")

    if baseline_json is not None and baseline_json.exists():
        baseline = json.loads(baseline_json.read_text())
        _comparison_table(summary, baseline).to_csv(
            details / "before_vs_after_comparison.csv", index=False
        )

    m = summary["at_sort_threshold"]
    print(f"\n=== TEST-SET EVALUATION at confidence >= {SORT_THRESHOLD} ===")
    print(
        f"sorting precision: {m['sorting_precision']}  (correct {m['correct']} / acted {m['acted_on']})"
    )
    print(
        f"wrong pile: {m['wrong_pile']}  not a toy: {m['not_a_toy']}  duplicate: {m['duplicate']}"
    )
    print(f"recall: {m['recall']}  (correct {m['correct']} / real toys {m['real_toys']})")
    print(f"\nOpen {eval_dir / 'summary.md'} for the full report.")
    return summary
