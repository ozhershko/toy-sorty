"""Pre-label unlabeled frames with a trained detector, for human review in Roboflow.

Frames already present in the given Roboflow exports (--exclude-dataset) are skipped. Output is grouped
by the video-level split, so each folder can be uploaded to the matching Roboflow split without leakage:

    <out>/train|valid|test/images/*.jpg   original 1280x720 frames (copied)
    <out>/train|valid|test/labels/*.txt   YOLO boxes "cls xc yc w h" (normalized; empty = no toy found)
    <out>/data.yaml                       class names for the Roboflow import
    <out>/review_queue.csv                one row per image, most uncertain first

Example (2-class helper model on the 2026-12-15 frames, skipping the hand-labeled seed frames):
    python vision/auto_label.py --weights experiments/runs/seed_2cls_helper/weights/best.pt \
        --images data/extracted_images_2026-12-15 --exclude-dataset data/datasets/dataset_seed_2cls \
        --out data/auto_labels/auto_labels_2026-12-15
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import pandas as pd
from ultralytics import YOLO

from common import (
    SORT_THRESHOLD,
    assert_safe_output,
    frame_key,
    list_images,
    resolve,
    split_for_video,
    video_index,
)

RTL_MARK = "‏"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--weights", default="experiments/runs/v1_49imgs/weights/best.pt")
    parser.add_argument(
        "--images", nargs="+", default=["data/extracted_images"], help="Folder(s) of vidNN_frameNNNN.jpg frames"
    )
    parser.add_argument(
        "--exclude-dataset",
        nargs="*",
        default=["data/datasets/dataset_v1"],
        help="Roboflow export(s) whose frames are already labeled and must be skipped",
    )
    parser.add_argument("--out", required=True, help="New output folder (must not exist)")
    parser.add_argument("--conf", type=float, default=0.25, help="Low floor keeps recall high for review")
    parser.add_argument("--imgsz", type=int, default=640, help="Square size the model was trained on")
    return parser.parse_args()


def already_labeled_keys(dataset_dir: Path) -> set[str]:
    """Return the 'vidNN_frameNNNN' keys of every image in a Roboflow export (all splits)."""
    if not dataset_dir.exists():
        return set()
    keys = (frame_key(p.name) for p in dataset_dir.glob("*/images/*"))
    return {k for k in keys if k}


def select_frames(images_dirs: list[Path], exclude: set[str]) -> tuple[list[Path], dict[str, int]]:
    """Choose unlabeled, well-named frames; return them with skip counts for the log."""
    selected: list[Path] = []
    skipped = {"duplicate_copy": 0, "already_labeled": 0, "bad_name": 0}
    for path in (p for d in images_dirs for p in list_images(d)):
        if path.name.startswith(RTL_MARK):
            skipped["duplicate_copy"] += 1
        elif frame_key(path.name) is None:
            skipped["bad_name"] += 1
        elif frame_key(path.name) in exclude:
            skipped["already_labeled"] += 1
        else:
            selected.append(path)
    return selected, skipped


def predict_normalized(model: YOLO, img_bgr, imgsz: int, conf: float) -> list[tuple[int, float, list[float]]]:
    """Predict on a stretched square copy (matching training) and return normalized xywh boxes."""
    square = cv2.resize(img_bgr, (imgsz, imgsz), interpolation=cv2.INTER_AREA)
    res = model.predict(source=square, imgsz=imgsz, conf=conf, verbose=False)[0]
    return [
        (int(c), float(s), xywhn.tolist())
        for c, s, xywhn in zip(res.boxes.cls.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.xywhn.cpu().numpy())
    ]


def main() -> None:
    args = parse_args()
    out_dir = resolve(args.out)
    assert_safe_output(out_dir)
    if out_dir.exists():
        raise FileExistsError(f"Output folder already exists: {out_dir}")

    exclude = set().union(*(already_labeled_keys(resolve(d)) for d in args.exclude_dataset))
    frames, skipped = select_frames([resolve(d) for d in args.images], exclude)
    print(f"Selected {len(frames)} frames to pre-label; skipped {skipped}.")

    model = YOLO(str(resolve(args.weights)))
    names = [model.names[i] for i in sorted(model.names)]

    rows = []
    for i, path in enumerate(frames, start=1):
        split = split_for_video(video_index(path.name))
        img_dir, lbl_dir = out_dir / split / "images", out_dir / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        dets = predict_normalized(model, cv2.imread(str(path)), args.imgsz, args.conf)
        shutil.copy2(path, img_dir / path.name)
        (lbl_dir / f"{path.stem}.txt").write_text(
            "".join(f"{c} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}\n" for c, _, (xc, yc, w, h) in dets)
        )

        confs = [s for _, s, _ in dets]
        uncertain = sum(s < SORT_THRESHOLD for s in confs)
        rows.append(
            {
                "image": path.name,
                "video": f"vid{video_index(path.name):02d}",
                "split": split,
                "detections": len(dets),
                **{f"n_{name.replace(' ', '_')}": sum(c == i for c, _, _ in dets) for i, name in enumerate(names)},
                "uncertain_lt_085": uncertain,
                "min_conf": round(min(confs), 4) if confs else None,
                "max_conf": round(max(confs), 4) if confs else None,
                # Empty predictions may be missed toys, so they are also flagged for review.
                "review_priority": "high" if uncertain or not dets else "normal",
            }
        )
        if i % 50 == 0 or i == len(frames):
            print(f"[{i}/{len(frames)}] pre-labeled")

    (out_dir / "data.yaml").write_text(
        "train: train/images\nval: valid/images\ntest: test/images\n\n"
        f"nc: {len(names)}\nnames: {names}\n"
    )
    queue = pd.DataFrame(rows).sort_values(
        ["review_priority", "min_conf"], ascending=[True, True], na_position="first"
    )
    queue.to_csv(out_dir / "review_queue.csv", index=False)

    print("\n=== AUTO-LABEL SUMMARY ===")
    print(queue.groupby("split").agg(images=("image", "count"), boxes=("detections", "sum")).to_string())
    print(f"High-priority review images: {(queue['review_priority'] == 'high').sum()}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
