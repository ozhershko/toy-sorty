"""Class-aware sorting metrics (vision/sorting_metrics.py) on hand-made images."""

from pathlib import Path

import pytest

from vision.common import read_class_names
from vision.compare_runs import comparison_markdown
from vision.sorting_metrics import ImageRecord, compute_metrics, judge_image, summary_markdown

NAMES = ["Lego tile", "cube"]
LEGO, CUBE = 0, 1
A = [100.0, 100.0, 200.0, 200.0]  # 100 px high in a 720 px image: medium
B = [400.0, 300.0, 700.0, 600.0]  # 300 px high: large
C = [900.0, 50.0, 940.0, 90.0]  # 40 px high: small


def rec(truths, preds, name="img.jpg"):
    return ImageRecord(name=name, width=1280, height=720, truths=truths, preds=preds)


def test_wrong_class_is_a_wrong_pile_not_a_correct_sort():
    """The old class-agnostic code counted this as correct."""
    r = judge_image(rec([(LEGO, A)], [(CUBE, 0.95, A)]), 0.85)
    assert [p[3] for p in r.pred_outcomes] == ["wrong_pile"]
    assert r.truth_outcomes == ["wrong_pile"]


def test_outcomes_of_each_kind():
    shifted = [105.0, 102.0, 205.0, 198.0]
    image = rec(
        [(LEGO, A), (CUBE, B), (CUBE, C)],
        [
            (LEGO, 0.97, A),  # correct
            (LEGO, 0.90, shifted),  # second box on A: duplicate
            (CUBE, 0.88, [1000.0, 500.0, 1100.0, 600.0]),  # nothing there: not a toy
            (CUBE, 0.60, B),  # below 0.85: B is not acted on
        ],
    )
    r = judge_image(image, 0.85)
    assert [p[3] for p in r.pred_outcomes] == ["correct", "duplicate", "not_a_toy"]
    assert r.truth_outcomes == ["correct", "not_acted", "not_acted"]
    # At a lower threshold the 0.60 box on B counts as correct.
    assert judge_image(image, 0.5).truth_outcomes == ["correct", "correct", "not_acted"]


def test_metrics_counts_and_confusion():
    images = [
        rec([(LEGO, A), (CUBE, B)], [(LEGO, 0.95, A), (LEGO, 0.9, B)], "a.jpg"),  # 1 ok, 1 wrong
        rec([(CUBE, B)], [(CUBE, 0.99, B)], "b.jpg"),  # correct
        rec([], [(CUBE, 0.91, A)], "empty1.jpg"),  # false alarm
        rec([], [(CUBE, 0.40, A)], "empty2.jpg"),  # below threshold: no false alarm
        rec([(LEGO, C)], [], "c.jpg"),  # missed frame
    ]
    m = compute_metrics(images, NAMES, 0.85)
    assert (m["acted_on"], m["correct"], m["wrong_pile"], m["not_a_toy"]) == (4, 2, 1, 1)
    assert m["sorting_precision"] == 0.5
    assert m["wrong_pile_rate"] == 0.25
    assert m["recall"] == 0.5  # 2 of 4 real toys
    assert m["not_acted"] == 1
    assert m["per_class"]["cube"] == {
        "real_toys": 2,
        "correct": 1,
        "recall": 0.5,
        "precision": 0.5,  # cube boxes: one correct, one on an empty frame
        "pushed_to_wrong_pile": 1,
    }
    assert m["per_class"]["Lego tile"]["precision"] == 0.5  # one Lego box was really a cube
    # rows: Lego, cube, not a toy; columns: Lego, cube, not acted on
    assert m["confusion"]["matrix"] == [[1, 0, 1], [1, 1, 0], [0, 1, 0]]
    assert m["frames"] == {
        "empty_frames": 2,
        "false_alarm_frames": 1,
        "false_alarm_rate": 0.5,
        "frames_with_toys": 3,
        "missed_frames": 1,
        "miss_rate": 0.3333,
    }
    sizes = {k.split()[0]: v for k, v in m["by_size"].items()}
    assert sizes["large"] == {"real_toys": 2, "correct": 1, "recall": 0.5}
    assert sizes["medium"] == {"real_toys": 1, "correct": 1, "recall": 1.0}
    assert sizes["small"] == {"real_toys": 1, "correct": 0, "recall": 0.0}
    assert m["mean_iou_correct"] == 1.0


def test_nothing_acted_on_gives_no_precision():
    m = compute_metrics([rec([(LEGO, A)], [(LEGO, 0.3, A)])], NAMES, 0.85)
    assert m["acted_on"] == 0 and m["sorting_precision"] is None and m["recall"] == 0.0


def test_reports_render(tmp_path: Path):
    images = [rec([(LEGO, A)], [(LEGO, 0.95, A)]), rec([], [])]
    summary = {
        "model": "test",
        "weights": "best.pt",
        "classes": NAMES,
        "at_sort_threshold": compute_metrics(images, NAMES, 0.85),
        "at_detect_threshold": compute_metrics(images, NAMES, 0.25),
        "mAP50": 0.9,
        "mAP50_95": 0.7,
        "mAP50_per_class": {"Lego tile": 0.9},
        "avg_inference_ms": 12.0,
    }
    text = summary_markdown(summary)
    assert "**100.0%**" in text and "## 3. Confusion matrix" in text
    table = comparison_markdown({"run_a/eval": summary, "run_b/eval": summary})
    assert "| Sorting precision (>= 0.85) | 100.0% | 100.0% |" in table
    assert "WARNING" not in table


def test_read_class_names(tmp_path: Path):
    path = tmp_path / "data.yaml"
    path.write_text("train: ../train/images\nnc: 2\nnames: ['Lego tile', 'cube']\n")
    assert read_class_names(path) == NAMES
    path.write_text("nc: 2\n")
    with pytest.raises(ValueError):
        read_class_names(path)
