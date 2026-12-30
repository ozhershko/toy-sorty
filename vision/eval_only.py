"""Evaluate an already-trained detector on the test split without retraining.

Example (V1 re-evaluation into a new folder):
    python vision/eval_only.py --run-dir experiments/runs/v1_49imgs \
        --eval-name custom_test_eval_fixed
"""

from __future__ import annotations

import argparse

from common import resolve
from evaluation import evaluate_on_test


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-dir", required=True, help="Training run folder containing weights/best.pt")
    parser.add_argument("--eval-name", required=True, help="New subfolder of --run-dir for the outputs")
    parser.add_argument("--dataset", default="data/datasets/dataset_v1", help="Dataset folder with data.yaml and test/")
    parser.add_argument("--baseline-json", default="experiments/results_baseline_fixed/baseline_summary.json")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_dir = resolve(args.run_dir)
    dataset = resolve(args.dataset)
    evaluate_on_test(
        weights=run_dir / "weights" / "best.pt",
        data_yaml=dataset / "data.yaml",
        images_dir=dataset / "test" / "images",
        labels_dir=dataset / "test" / "labels",
        eval_dir=run_dir / args.eval_name,
        baseline_json=resolve(args.baseline_json),
        model_label=f"Fine-Tuned YOLO11 ({run_dir.name})",
    )


if __name__ == "__main__":
    main()
