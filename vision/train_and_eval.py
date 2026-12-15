"""Fine-tune a YOLO11 detector on a toy dataset, then run the test-set evaluation suite.

Example:
    python vision/train_and_eval.py --dataset data/datasets/dataset_v2 --run-name v2_full_dataset
    python vision/train_and_eval.py --run-name sanity_2ep --epochs 2      # quick smoke test
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ultralytics import YOLO

from common import RUNS_DIR, assert_safe_output, resolve
from evaluation import evaluate_on_test

RUNS_PROJECT = RUNS_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run-name", required=True, help="New, unique run name (e.g. v2_full_dataset)")
    parser.add_argument("--dataset", default="data/datasets/dataset_v1", help="Dataset folder with data.yaml")
    parser.add_argument("--model", default="experiments/pretrained/yolo11n.pt", help="Starting weights (experiments/pretrained/yolo11n.pt or yolo11s.pt)")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--baseline-json", default="experiments/results_baseline_fixed/baseline_summary.json")
    return parser.parse_args()


def train(args: argparse.Namespace, data_yaml: Path) -> Path:
    """Fine-tune the model and return the run directory."""
    run_dir = RUNS_PROJECT / args.run_name
    if run_dir.exists():
        raise FileExistsError(f"Run folder already exists: {run_dir}. Choose a new --run-name.")
    assert_safe_output(run_dir)

    model = YOLO(str(resolve(args.model)))
    results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        hsv_h=0.015,
        hsv_s=0.5,
        hsv_v=0.4,
        degrees=15.0,
        fliplr=0.5,
        project=str(RUNS_PROJECT),
        name=args.run_name,
        exist_ok=False,
    )
    return Path(results.save_dir)


def main() -> None:
    args = parse_args()
    dataset = resolve(args.dataset)
    data_yaml = dataset / "data.yaml"
    run_dir = train(args, data_yaml)
    evaluate_on_test(
        weights=run_dir / "weights" / "best.pt",
        data_yaml=data_yaml,
        images_dir=dataset / "test" / "images",
        labels_dir=dataset / "test" / "labels",
        eval_dir=run_dir / "custom_test_eval",
        baseline_json=resolve(args.baseline_json),
        model_label=f"Fine-Tuned YOLO11 ({args.run_name})",
    )


if __name__ == "__main__":
    main()
