"""Pick a small, spread-out seed set of frames to label by hand, grouped by the video-level split.

For each train/valid video, frames are taken evenly across the video (start, middle, end), more from
busier videos. Test videos are skipped: the seed set only trains a helper model for pre-labeling.
Frames are copied, never moved or renamed, so each folder can be uploaded to the matching Roboflow split:

    <out>/train/*.jpg
    <out>/valid/*.jpg
    <out>/seed_list.csv   image, video, split

Example:
    python vision/pick_seed.py --images data/extracted_images_2026-12-15 --out data/seed_2026-12-24
"""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import defaultdict
from pathlib import Path

from common import list_images, resolve, split_for_video, video_index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--images", required=True, help="Folder of cleaned vidNN_frameNNNN.jpg frames"
    )
    parser.add_argument("--out", required=True, help="New output folder (must not exist)")
    parser.add_argument("--per-video", type=int, default=2, help="Frames per video with few frames")
    parser.add_argument(
        "--per-busy-video", type=int, default=3, help="Frames per video with many frames"
    )
    parser.add_argument(
        "--busy-min-frames", type=int, default=60, help="A video with this many frames is busy"
    )
    return parser.parse_args()


def spread(items: list[Path], k: int) -> list[Path]:
    """Return k items spread evenly from first to last (all items if there are k or fewer)."""
    if len(items) <= k:
        return items
    if k == 1:
        return [items[len(items) // 2]]
    return [items[round(i * (len(items) - 1) / (k - 1))] for i in range(k)]


def main() -> None:
    args = parse_args()
    images_dir, out_dir = resolve(args.images), resolve(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Output folder already exists: {out_dir}")

    by_video: dict[int, list[Path]] = defaultdict(list)
    for path in list_images(images_dir):
        idx = video_index(path.name)
        if idx is not None:
            by_video[idx].append(path)

    rows = []
    for idx in sorted(by_video):
        split = split_for_video(idx)
        if split == "test":
            continue
        frames = by_video[idx]
        k = args.per_busy_video if len(frames) >= args.busy_min_frames else args.per_video
        dest = out_dir / split
        dest.mkdir(parents=True, exist_ok=True)
        for path in spread(frames, k):
            shutil.copy2(path, dest / path.name)
            rows.append({"image": path.name, "video": f"vid{idx:02d}", "split": split})

    with (out_dir / "seed_list.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image", "video", "split"])
        writer.writeheader()
        writer.writerows(rows)

    counts = defaultdict(int)
    for row in rows:
        counts[row["split"]] += 1
    print(f"Seed set: {len(rows)} frames ({dict(counts)}) -> {out_dir}")


if __name__ == "__main__":
    main()
