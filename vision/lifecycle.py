"""Separate class-aware evaluation. Never modify prior evaluation directories."""

import json
import shutil
from argparse import ArgumentParser
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from vision.common import (
    IOU_THRESHOLD,
    PROTECTED_DIRS,
    SORT_THRESHOLD,
    UNSORTED_MIN_THRESHOLD,
    compute_iou,
    list_images,
    parse_yolo_row,
    split_for_video,
    video_index,
)
from vision.local import LocalYOLO


def validate(root: Path) -> list[str]:
    meta = yaml.safe_load((root / "data.yaml").read_text(encoding="utf8"))
    if meta.get("download"):
        raise ValueError("remote dataset actions are not allowed")
    if "path" in meta and Path(meta["path"]).resolve() != root.resolve():
        raise ValueError("dataset path mismatch")
    for key, split in [("train", "train"), ("val", "valid"), ("test", "test")]:
        if key in meta and (root / meta[key]).resolve() != (root / split / "images").resolve():
            raise ValueError(f"unexpected split path {key}")
    names = meta["names"]
    if isinstance(names, dict):
        names = [names[i] for i in range(len(names))]
    if not names or len(set(names)) != len(names) or len(names) != meta.get("nc", len(names)):
        raise ValueError("class mapping")
    for split in ("train", "valid", "test"):
        folder = root / split
        images = list_images(folder / "images")
        if not images:
            raise ValueError(f"empty {split}")
        labels = {p.stem for p in (folder / "labels").glob("*.txt")}
        if labels != {p.stem for p in images} or len(labels) != len(images):
            raise ValueError("unpaired labels")
        for p in images:
            idx = video_index(p.name)
            if idx is None or split_for_video(idx) != split:
                raise ValueError(f"wrong video split {p.name}")
            if cv2.imread(str(p)) is None:
                raise ValueError(f"unreadable {p.name}")
            for line in (folder / "labels" / (p.stem + ".txt")).read_text().splitlines():
                if not line.strip():
                    continue
                row = list(map(float, line.split()))
                box = parse_yolo_row(row)
                if (
                    not box
                    or row[0] != box[0]
                    or not 0 <= box[0] < len(names)
                    or not all(0 <= v <= 1 for v in row[1:])
                    or box[1] >= box[3]
                    or box[2] >= box[4]
                ):
                    raise ValueError(f"bad label {p.name}")
    return names


def confusion(names: list[str], records: list, threshold: float) -> dict:
    # Rows are ground truth plus background, columns are predicted class plus reject/miss.
    matrix = np.zeros((len(names) + 1, len(names) + 1), int)
    for truths, pred in records:
        left = list(truths)
        for label, confidence, box in sorted(pred, key=lambda item: -item[1]):
            if confidence < threshold:
                continue
            iou, i = max(
                ((compute_iou(box, gt[1:]), i) for i, gt in enumerate(left)), default=(0, None)
            )
            actual = left.pop(i)[0] if iou >= IOU_THRESHOLD else -1
            matrix[actual, names.index(label)] += 1
        for gt in left:
            matrix[gt[0], -1] += 1

    def ratio(a, b):
        return float(a / b) if b else None

    summary = {
        name: dict(
            precision=ratio(matrix[i, i], matrix[:, i].sum()),
            recall=ratio(matrix[i, i], matrix[i].sum()),
            rejected_or_missed=ratio(matrix[i, -1], matrix[i].sum()),
        )
        for i, name in enumerate(names)
    }
    return dict(classes=names, threshold=threshold, confusion=matrix.tolist(), metrics=summary)


def evaluate(
    root: Path, names: list[str], det: LocalYOLO, threshold: float, split: str = "test"
) -> dict:
    records = []
    times = []
    for p in list_images(root / split / "images"):
        img = cv2.imread(str(p))
        h, w = img.shape[:2]
        truths = []
        for line in (root / split / "labels" / (p.stem + ".txt")).read_text().splitlines():
            if line.strip():
                i, x, y, r, b = parse_yolo_row(list(map(float, line.split())))
                truths.append((i, x * w, y * h, r * w, b * h))
        if not records:
            det.predict(img)
        start = perf_counter()
        pred = det.predict(img)
        times.append((perf_counter() - start) * 1000)
        records.append((truths, pred))
    return dict(
        **confusion(names, records, threshold),
        resize=det.resize,
        images=len(records),
        split=split,
        predict_ms_p50_p95=np.percentile(times, [50, 95]).tolist(),
    )


def main() -> None:
    cli = ArgumentParser()
    cli.add_argument("action", choices=["validate", "evaluate", "export"])
    cli.add_argument("dataset", type=Path)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--format", choices=["pt", "onnx", "ncnn"], default="pt")
    cli.add_argument("--out", type=Path)
    cli.add_argument("--split", choices=["valid", "test"], default="test")
    cli.add_argument("--size", type=int, default=640)
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--resize", choices=["stretch", "letterbox"], default="stretch")
    cli.add_argument("--threshold", type=float, default=SORT_THRESHOLD)
    args = cli.parse_args()
    names = validate(args.dataset)
    if args.action == "validate":
        print(names)
        return
    if not args.out or not args.weights or not UNSORTED_MIN_THRESHOLD <= args.threshold <= 1:
        cli.error("supply --out, --weights and valid threshold")
    out = args.out.resolve()
    if any(p == out or p in out.parents for p in PROTECTED_DIRS):
        raise ValueError("protected path")
    out.mkdir(parents=True, exist_ok=False)
    weights = args.weights.resolve(strict=True)
    if args.action == "export":
        if weights.suffix != ".pt" or args.format == "pt":
            cli.error("export .pt to onnx or ncnn")
        weights = Path(shutil.copy2(weights, out))
    model = dict(
        path=weights,
        format="pt" if args.action == "export" else args.format,
        size=args.size,
        backend=args.device,
        resize=args.resize,
    )
    det = LocalYOLO(model, names, UNSORTED_MIN_THRESHOLD)
    if args.action == "export":
        print(
            det.model.export(
                format=args.format, imgsz=args.size, device=args.device, simplify=False
            )
        )
    else:
        result = evaluate(args.dataset, names, det, args.threshold, args.split)
        (out / "class_metrics.json").write_text(json.dumps(result, indent=2))
        print(result)


if __name__ == "__main__":
    main()
