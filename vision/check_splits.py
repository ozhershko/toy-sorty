"""Check a Roboflow export against the video-level split before training.

For every image in <dataset>/train|valid|test/images it checks that:
  * its name still contains 'vidNN_frameNNNN' (Roboflow appends a suffix, which is fine),
  * its video belongs to that split in VIDEO_SPLITS (catches Roboflow re-splitting or rebalancing),
  * no video, and no frame, appears in two splits (repeats inside train are augmentation copies).
It also prints images, boxes per class and empty (background) images per split.
Exit code 1 if any check fails.

Example:
    python vision/check_splits.py --dataset data/datasets/dataset_seed_2cls
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from collections import Counter, defaultdict

from common import frame_key, list_images, resolve, split_for_video, video_index

SPLITS = ("train", "valid", "test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--dataset", required=True, help="Roboflow export folder with data.yaml")
    return parser.parse_args()


def main() -> None:
    dataset = resolve(parse_args().dataset)
    # Roboflow writes the class list on one line: names: ['Lego tile', 'cube']
    match = re.search(r"^names:\s*(\[.*\])\s*$", (dataset / "data.yaml").read_text(), re.MULTILINE)
    if not match:
        sys.exit(f"Could not read the 'names: [...]' line of {dataset / 'data.yaml'}")
    names = ast.literal_eval(match.group(1))

    errors: list[str] = []
    videos_in_split: dict[int, set[str]] = defaultdict(set)
    frame_seen: dict[str, str] = {}
    print(f"Dataset: {dataset}\nClasses: {names}\n")
    print(f"{'split':6} {'images':>7} {'empty':>6} " + " ".join(f"{n:>10}" for n in names))

    for split in SPLITS:
        images_dir = dataset / split / "images"
        if not images_dir.exists():
            continue
        boxes: Counter[int] = Counter()
        n_images = n_empty = 0
        for img in list_images(images_dir):
            n_images += 1
            key = frame_key(img.name)
            if key is None:
                errors.append(f"{split}: no vidNN_frameNNNN in name: {img.name}")
                continue
            # The same frame several times in one split is Roboflow augmentation; across splits it leaks.
            if key in frame_seen and frame_seen[key] != split:
                errors.append(f"{split}: {key} also in {frame_seen[key]}")
            frame_seen[key] = split
            vid = video_index(img.name)
            videos_in_split[vid].add(split)
            try:
                expected = split_for_video(vid)
            except ValueError:
                errors.append(f"{split}: vid{vid:02d} is not in VIDEO_SPLITS ({img.name})")
                expected = split
            if expected != split:
                errors.append(f"{split}: {key} belongs to '{expected}' (vid{vid:02d})")
            label = dataset / split / "labels" / f"{img.stem}.txt"
            rows = (
                [r.split() for r in label.read_text().splitlines() if r.strip()]
                if label.exists()
                else []
            )
            if not rows:
                n_empty += 1
            boxes.update(int(r[0]) for r in rows)
        print(
            f"{split:6} {n_images:>7} {n_empty:>6} "
            + " ".join(f"{boxes[i]:>10}" for i in range(len(names)))
        )

    for vid, splits in sorted(videos_in_split.items()):
        if len(splits) > 1:
            errors.append(f"vid{vid:02d} appears in several splits: {sorted(splits)}")

    if errors:
        print(f"\nFAILED: {len(errors)} problem(s)")
        for err in errors[:50]:
            print("  " + err)
        if len(errors) > 50:
            print(f"  ... and {len(errors) - 50} more")
        sys.exit(1)
    print(
        "\nOK: every image is in the split of its video; no video or frame appears in two splits."
    )


if __name__ == "__main__":
    main()
