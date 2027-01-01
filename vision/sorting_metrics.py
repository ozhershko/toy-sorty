"""Class-aware sorting metrics for the toy detector: what the robot would do at a threshold.

Pure Python (no model, no OpenCV), so it is unit-tested in CI. ``evaluation.py`` runs the model
and feeds the cached predictions in here.

How one image is judged at a confidence threshold:
1. Keep the predictions with confidence >= threshold ("the robot acts on these"), highest first.
2. Match each kept prediction to the unmatched ground-truth toy it overlaps most (IoU >= 0.5),
   whatever the class. The outcome of that prediction is then:
   - ``correct``: same class, pushed to the right pile;
   - ``wrong_pile``: other class, pushed to the wrong pile (the worst error);
   - ``duplicate``: no free toy left, but it overlaps a toy that already has a box;
   - ``not_a_toy``: it overlaps no toy at all (background, a hand, a shoe).
3. A ground-truth toy that no kept prediction matched is ``not_acted``: the robot leaves it for
   now (low confidence or not detected at all) and can look again from another angle.
"""

from __future__ import annotations

from dataclasses import dataclass, field

try:  # imported as vision.sorting_metrics (tests) or as a sibling script module
    from vision.common import IOU_THRESHOLD, compute_iou
except ModuleNotFoundError:  # pragma: no cover - script mode (python vision/...)
    from common import IOU_THRESHOLD, compute_iou

OUTCOMES = ("correct", "wrong_pile", "not_a_toy", "duplicate")

# Toy size = ground-truth box height as a fraction of the image height. Near toys look large.
SIZE_BUCKETS = (("small (<10% of image height)", 0.0, 0.10),
                ("medium (10-25%)", 0.10, 0.25),
                ("large (>=25%, near the robot)", 0.25, 1.01))  # fmt: skip


@dataclass
class ImageRecord:
    """Ground truth and cached predictions of one test image (boxes are pixel x1, y1, x2, y2)."""

    name: str
    width: int
    height: int
    truths: list[tuple[int, list[float]]]  # (class id, box)
    preds: list[tuple[int, float, list[float]]]  # (class id, confidence, box)
    inference_ms: float = 0.0


@dataclass
class ImageResult:
    """Outcome of every kept prediction and of every ground-truth toy in one image."""

    pred_outcomes: list[tuple[int, float, list[float], str, float]] = field(default_factory=list)
    truth_outcomes: list[str] = field(default_factory=list)  # correct / wrong_pile / not_acted
    truth_pred_class: list[int | None] = field(default_factory=list)  # class it was pushed as


def judge_image(
    record: ImageRecord, threshold: float, iou_threshold: float = IOU_THRESHOLD
) -> ImageResult:
    """Judge one image at a confidence threshold (see the module docstring)."""
    kept = sorted((p for p in record.preds if p[1] >= threshold), key=lambda p: -p[1])
    result = ImageResult(
        truth_outcomes=["not_acted"] * len(record.truths),
        truth_pred_class=[None] * len(record.truths),
    )
    matched: set[int] = set()
    for cls, conf, box in kept:
        ious = [compute_iou(box, t_box) for _, t_box in record.truths]
        free = [(iou, i) for i, iou in enumerate(ious) if i not in matched]
        best_iou, best = max(free, default=(0.0, -1))
        if best >= 0 and best_iou >= iou_threshold:
            matched.add(best)
            outcome = "correct" if cls == record.truths[best][0] else "wrong_pile"
            result.truth_outcomes[best] = outcome
            result.truth_pred_class[best] = cls
            result.pred_outcomes.append((cls, conf, box, outcome, best_iou))
        elif any(ious[i] >= iou_threshold for i in matched):
            result.pred_outcomes.append((cls, conf, box, "duplicate", 0.0))
        else:
            result.pred_outcomes.append((cls, conf, box, "not_a_toy", best_iou))
    return result


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def size_bucket(box: list[float], image_height: int) -> str:
    """Name of the size bucket of a ground-truth box."""
    frac = (box[3] - box[1]) / image_height
    return next(name for name, lo, hi in SIZE_BUCKETS if lo <= frac < hi)


def compute_metrics(records: list[ImageRecord], names: list[str], threshold: float) -> dict:
    """All sorting metrics at one confidence threshold."""
    n = len(names)
    counts = dict.fromkeys(OUTCOMES, 0)
    # Rows: real class, then "not a toy". Columns: predicted class, then "not acted on".
    confusion = [[0] * (n + 1) for _ in range(n + 1)]
    gt_per_class = [0] * n
    correct_per_class = [0] * n
    wrong_pile_per_class = [0] * n  # real toys of this class pushed to the other pile
    acted_per_class = [0] * n  # kept predictions of this class (excluding duplicates)
    correct_ious: list[float] = []
    sizes = {name: [0, 0] for name, _, _ in SIZE_BUCKETS}  # bucket -> [toys, correct]
    empty_frames = false_alarm_frames = toy_frames = missed_frames = 0

    for rec in records:
        res = judge_image(rec, threshold)
        for cls, _, _, outcome, iou in res.pred_outcomes:
            counts[outcome] += 1
            if outcome != "duplicate":
                acted_per_class[cls] += 1
            if outcome == "not_a_toy":
                confusion[n][cls] += 1
            if outcome == "correct":
                correct_ious.append(iou)
        # Confusion cells for real toys come from the truth side (one entry per real toy).
        for (t_cls, t_box), outcome, p_cls in zip(
            rec.truths, res.truth_outcomes, res.truth_pred_class
        ):
            gt_per_class[t_cls] += 1
            bucket = sizes[size_bucket(t_box, rec.height)]
            bucket[0] += 1
            confusion[t_cls][n if p_cls is None else p_cls] += 1
            if outcome == "correct":
                correct_per_class[t_cls] += 1
                bucket[1] += 1
            elif outcome == "wrong_pile":
                wrong_pile_per_class[t_cls] += 1
        acted_any = bool(res.pred_outcomes)
        if rec.truths:
            toy_frames += 1
            missed_frames += not acted_any
        else:
            empty_frames += 1
            false_alarm_frames += acted_any

    acted = counts["correct"] + counts["wrong_pile"] + counts["not_a_toy"] + counts["duplicate"]
    total_gt = sum(gt_per_class)
    per_class = {
        name: {
            "real_toys": gt_per_class[i],
            "correct": correct_per_class[i],
            "recall": _ratio(correct_per_class[i], gt_per_class[i]),
            "precision": _ratio(correct_per_class[i], acted_per_class[i]),
            "pushed_to_wrong_pile": wrong_pile_per_class[i],
        }
        for i, name in enumerate(names)
    }
    return {
        "threshold": threshold,
        "images": len(records),
        "real_toys": total_gt,
        "acted_on": acted,
        **counts,
        "not_acted": total_gt - counts["correct"] - counts["wrong_pile"],
        "sorting_precision": _ratio(counts["correct"], acted),
        "wrong_pile_rate": _ratio(counts["wrong_pile"], acted),
        "recall": _ratio(counts["correct"], total_gt),
        "per_class": per_class,
        "confusion": {
            "rows": [*names, "not a toy"],
            "columns": [*names, "not acted on"],
            "matrix": confusion,
        },
        "frames": {
            "empty_frames": empty_frames,
            "false_alarm_frames": false_alarm_frames,
            "false_alarm_rate": _ratio(false_alarm_frames, empty_frames),
            "frames_with_toys": toy_frames,
            "missed_frames": missed_frames,
            "miss_rate": _ratio(missed_frames, toy_frames),
        },
        "by_size": {
            name: {"real_toys": t, "correct": c, "recall": _ratio(c, t)}
            for name, (t, c) in sizes.items()
        },
        "mean_iou_correct": _ratio(sum(correct_ious), len(correct_ious)),
    }


SWEEP_COLUMNS = (
    "threshold", "acted_on", "correct", "wrong_pile", "not_a_toy", "duplicate", "not_acted",
    "sorting_precision", "wrong_pile_rate", "recall",
)  # fmt: skip


def sweep_row(metrics: dict, names: list[str]) -> dict:
    """Flatten the metrics of one threshold into one row of the threshold-sweep table."""
    row = {k: metrics[k] for k in SWEEP_COLUMNS}
    for name in names:
        row[f"recall_{name}"] = metrics["per_class"][name]["recall"]
        row[f"precision_{name}"] = metrics["per_class"][name]["precision"]
    row["false_alarm_frames"] = metrics["frames"]["false_alarm_frames"]
    row["missed_frames"] = metrics["frames"]["missed_frames"]
    return row


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def summary_markdown(summary: dict) -> str:
    """Human-readable report of one evaluation (the file people should open first)."""
    m = summary["at_sort_threshold"]
    low = summary["at_detect_threshold"]
    names = summary["classes"]
    th, th_low = m["threshold"], low["threshold"]
    per_class_counts = ", ".join(f"{m['per_class'][c]['real_toys']} {c}" for c in names)
    lines = [
        f"# Test-set evaluation: {summary['model']}",
        "",
        f"- Weights: `{summary['weights']}`",
        f"- Test set: {m['images']} images, {m['real_toys']} real toys ({per_class_counts}), "
        f"{m['frames']['empty_frames']} empty frames.",
        f"- The robot acts on a box when its confidence is >= {th}. "
        "A match needs >= 50% box overlap (IoU); the class must also be right to count as correct.",
        "",
        f"## 1. Headline numbers at confidence >= {th}",
        "",
        "| Measurement | Value | Robot question |",
        "|---|---|---|",
        f"| Sorting precision | **{_pct(m['sorting_precision'])}** "
        f"({m['correct']} of {m['acted_on']} boxes acted on) | When it pushes, is it right? "
        "Target > 90-95%. |",
        f"| Wrong-pile rate | {_pct(m['wrong_pile_rate'])} ({m['wrong_pile']} boxes) "
        "| How often a toy goes to the other class's pile (worst error). |",
        f"| Recall | {_pct(m['recall'])} ({m['correct']} of {m['real_toys']} toys) "
        "| How many toys it sorts without a second look. |",
        f"| False-alarm frames | {m['frames']['false_alarm_frames']} of "
        f"{m['frames']['empty_frames']} empty frames | Does it act when there is no toy? |",
        f"| Box tightness (mean IoU of correct boxes) | {m['mean_iou_correct'] or 'n/a'} "
        "| Is the box tight enough to read depth from its inner part? |",
        "",
        "### Errors among the boxes the robot would act on",
        "",
        "| Outcome | Count | Meaning |",
        "|---|---|---|",
        f"| correct | {m['correct']} | Right toy, right pile |",
        f"| wrong pile | {m['wrong_pile']} | Real toy, wrong class (sorting error) |",
        f"| not a toy | {m['not_a_toy']} | Box on background, a hand, a shoe (wasted trip) |",
        f"| duplicate | {m['duplicate']} | Second box on a toy that already has one |",
        f"| real toys not acted on | {m['not_acted']} | Left for now (low confidence or missed) |",
        "",
        "## 2. Per class",
        "",
        "| Class | Real toys | Correct | Recall | Precision | Pushed to the wrong pile |",
        "|---|---|---|---|---|---|",
        *(
            f"| {c} | {v['real_toys']} | {v['correct']} | {_pct(v['recall'])} "
            f"| {_pct(v['precision'])} | {v['pushed_to_wrong_pile']} |"
            for c, v in m["per_class"].items()
        ),
        "",
        "## 3. Confusion matrix (rows = real, columns = what the robot would do)",
        "",
        "| real \\ predicted | " + " | ".join(m["confusion"]["columns"]) + " |",
        "|---" * (len(m["confusion"]["columns"]) + 1) + "|",
        *(
            f"| {row} | " + " | ".join(str(v) for v in values) + " |"
            for row, values in zip(m["confusion"]["rows"], m["confusion"]["matrix"])
        ),
        "",
        "Off-diagonal cells between the classes are wrong-pile errors. The `not a toy` row is boxes "
        "on background; the `not acted on` column is real toys left for now. Duplicates are not in "
        "the matrix.",
        "",
        "## 4. Is there a toy in front of the robot? (whole frames)",
        "",
        "| Threshold | False-alarm frames (empty frames with a box) "
        "| Missed frames (frames with toys but no box) |",
        "|---|---|---|",
        *(
            f"| >= {x['threshold']} | {x['frames']['false_alarm_frames']} of "
            f"{x['frames']['empty_frames']} ({_pct(x['frames']['false_alarm_rate'])}) "
            f"| {x['frames']['missed_frames']} of {x['frames']['frames_with_toys']} "
            f"({_pct(x['frames']['miss_rate'])}) |"
            for x in (low, m)
        ),
        "",
        f"At >= {th_low} the robot would notice a possible toy and drive closer; "
        f"at >= {th} it would push.",
        "",
        "## 5. Recall by toy size",
        "",
        "| Size | Real toys | Correct | Recall |",
        "|---|---|---|---|",
        *(
            f"| {b} | {v['real_toys']} | {v['correct']} | {_pct(v['recall'])} |"
            for b, v in m["by_size"].items()
        ),
        "",
        "The robot pushes near (large) toys, so that row matters most.",
        "",
        "## 6. Secondary numbers (for comparing runs and for the report)",
        "",
        "| Measurement | Value |",
        "|---|---|",
        f"| mAP@50 (Ultralytics, all thresholds) | {summary['mAP50']} |",
        f"| mAP@50-95 (also rewards tight boxes) | {summary['mAP50_95']} |",
        *(f"| mAP@50 {c} | {v} |" for c, v in summary["mAP50_per_class"].items()),
        f"| Inference time on this computer | {summary['avg_inference_ms']} ms/image "
        "(not the Raspberry Pi: measure there separately) |",
        "",
        "## Files in this folder",
        "",
        "- `summary.md` (this file), `summary.json` (the same numbers, used by `compare_runs.py`).",
        "- `annotated_test_images/`: every test image with boxes drawn. Files starting with "
        "`ACT_ERROR_` contain a wrong-pile, not-a-toy or duplicate box at the sort threshold. "
        "Colors: thin blue = real toy; green = correct; red = wrong pile; magenta = not a toy; "
        "gray = duplicate; orange = below the sort threshold (not acted on); yellow frame = real "
        "toy not acted on.",
        "- `details/threshold_sweep.csv`: the headline numbers for every threshold 0.10-0.95.",
        "- `details/threshold_tradeoff.png`: precision, wrong-pile rate and recall vs threshold.",
        "- `details/per_image.csv`: outcome counts per test image.",
        "- `details/ultralytics_val/`: Ultralytics' own test report (PR curves, confusion plot).",
    ]
    return "\n".join(lines) + "\n"
