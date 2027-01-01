"""Put two or more test-set evaluations side by side (e.g. our data only vs. + square_pick).

Each argument is an evaluation folder written by ``evaluation.py`` (it holds ``summary.json``).
Compare only evaluations made on the same test set, or the numbers are not comparable.

Example:
    python vision/compare_runs.py experiments/runs/v2_ours/custom_test_eval \
        experiments/runs/v2_plus_square_pick/custom_test_eval --out experiments/compare_v2.md
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable

try:
    from vision.common import resolve
except ModuleNotFoundError:  # pragma: no cover - script mode
    from common import resolve


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def comparison_markdown(summaries: dict[str, dict]) -> str:
    """Markdown table: one column per evaluation, one row per headline measurement."""
    runs = list(summaries)
    first = summaries[runs[0]]
    names = first["classes"]
    th = first["at_sort_threshold"]["threshold"]

    def at(s: dict) -> dict:
        return s["at_sort_threshold"]

    rows: list[tuple[str, Callable[[dict], str]]] = [
        (f"Sorting precision (>= {th})", lambda s: _pct(at(s)["sorting_precision"])),
        ("Wrong-pile boxes", lambda s: str(at(s)["wrong_pile"])),
        ("Not-a-toy boxes", lambda s: str(at(s)["not_a_toy"])),
        ("Duplicate boxes", lambda s: str(at(s)["duplicate"])),
        (f"Recall (>= {th})", lambda s: _pct(at(s)["recall"])),
        *((f"Recall {c}", lambda s, c=c: _pct(at(s)["per_class"][c]["recall"])) for c in names),
        *(
            (f"Precision {c}", lambda s, c=c: _pct(at(s)["per_class"][c]["precision"]))
            for c in names
        ),
        ("False-alarm frames", lambda s: str(at(s)["frames"]["false_alarm_frames"])),
        ("Missed frames", lambda s: str(at(s)["frames"]["missed_frames"])),
        *(
            (f"Recall, {b}", lambda s, b=b: _pct(at(s)["by_size"][b]["recall"]))
            for b in at(first)["by_size"]
        ),
        ("Box tightness (mean IoU)", lambda s: str(at(s)["mean_iou_correct"])),
        ("mAP@50", lambda s: str(s["mAP50"])),
        ("mAP@50-95", lambda s: str(s["mAP50_95"])),
        ("Test images / real toys", lambda s: f"{at(s)['images']} / {at(s)['real_toys']}"),
    ]
    lines = [
        "| Measurement | " + " | ".join(runs) + " |",
        "|---" * (len(runs) + 1) + "|",
        *(
            f"| {label} | " + " | ".join(get(summaries[r]) for r in runs) + " |"
            for label, get in rows
        ),
    ]
    sizes = {(at(s)["images"], at(s)["real_toys"]) for s in summaries.values()}
    if len(sizes) > 1:
        lines += ["", "WARNING: the evaluations use different test sets; do not compare them."]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("eval_dirs", nargs="+", help="Evaluation folders that contain summary.json")
    parser.add_argument("--out", help="Optional new .md file to save the table to")
    args = parser.parse_args()

    summaries = {}
    for d in args.eval_dirs:
        folder = resolve(d)
        summary_path = folder / "summary.json"
        if not summary_path.exists():
            raise SystemExit(f"No summary.json in {folder} (evaluate it again with eval_only.py)")
        label = f"{folder.parent.name}/{folder.name}"
        while label in summaries:
            label += "'"
        summaries[label] = json.loads(summary_path.read_text())

    table = comparison_markdown(summaries)
    print(table)
    if args.out:
        out = resolve(args.out)
        if out.exists():
            raise SystemExit(f"{out} already exists; choose a new file name")
        out.write_text(table, encoding="utf-8")
        print(f"Saved to {out}")


if __name__ == "__main__":
    main()
