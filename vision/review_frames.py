"""Review frames one by one with the keyboard and move the good ones to another folder.

Each image is shown large. Keys:
    K or Right arrow   keep: move the frame to --keep-dir
    D or Left arrow    skip: leave it where it is
    U or Backspace     undo the last decision (moves a kept frame back)
    Q or Esc           quit; the next run resumes at the first frame not yet decided

Decisions are logged in <src>/_review_log.csv, so you can stop and continue at any time.
File names never change.

Example (rescue good frames from the automatic blur pass):
    python vision/review_frames.py --src data/nonsense/blur_2026-12-15 --keep-dir data/extracted_images_2026-12-15
"""

from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from common import list_images, resolve

WINDOW = "review_frames"
LOG_NAME = "_review_log.csv"
MAX_W, MAX_H = 1400, 800

KEEP_KEYS = {ord("k"), ord("K"), 2555904, 83}  # 'k', Right arrow (Windows / Linux codes)
SKIP_KEYS = {ord("d"), ord("D"), 2424832, 81}  # 'd', Left arrow
UNDO_KEYS = {ord("u"), ord("U"), 8}  # 'u', Backspace
QUIT_KEYS = {ord("q"), ord("Q"), 27}  # 'q', Esc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--src", required=True, help="Folder of frames to review")
    parser.add_argument(
        "--keep-dir", required=True, help="Existing folder that kept frames move into"
    )
    return parser.parse_args()


def load_log(log_path: Path) -> list[tuple[str, str]]:
    """Return the logged (file name, decision) pairs in order."""
    if not log_path.exists():
        return []
    with log_path.open(newline="") as f:
        return [(row[0], row[1]) for row in csv.reader(f) if len(row) == 2]


def save_log(log_path: Path, decisions: list[tuple[str, str]]) -> None:
    """Rewrite the log so it always matches the decisions in memory."""
    with log_path.open("w", newline="") as f:
        csv.writer(f).writerows(decisions)


def render(path: Path, position: int, total: int, kept: int) -> np.ndarray:
    """Load a frame, shrink it to fit the screen, and draw the status line on top."""
    img = cv2.imread(str(path))
    scale = min(MAX_W / img.shape[1], MAX_H / img.shape[0], 1.0)
    img = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
    status = (
        f"{position}/{total}  kept {kept}  {path.name}   K/Right=keep  D/Left=skip  U=undo  Q=quit"
    )
    cv2.rectangle(img, (0, 0), (img.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(img, status, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    return img


def main() -> None:
    args = parse_args()
    src, keep_dir = resolve(args.src), resolve(args.keep_dir)
    if not keep_dir.is_dir():
        raise SystemExit(f"--keep-dir does not exist: {keep_dir}")
    log_path = src / LOG_NAME

    decisions = load_log(log_path)
    decided = {name for name, _ in decisions}
    # Frames still in src plus frames already kept, in name order, so undo can step back over both.
    queue = sorted({p.name for p in list_images(src)} | decided)
    total = len(queue)

    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    i = next((n for n, name in enumerate(queue) if name not in decided), total)
    while i < total:
        name = queue[i]
        kept = sum(d == "keep" for _, d in decisions)
        cv2.imshow(WINDOW, render(src / name, i + 1, total, kept))
        key = cv2.waitKeyEx(0)

        if key in QUIT_KEYS or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in UNDO_KEYS:
            if not decisions:
                continue
            last, decision = decisions.pop()
            if decision == "keep":
                shutil.move(str(keep_dir / last), str(src / last))
            save_log(log_path, decisions)
            i = queue.index(last)
            continue
        if key in KEEP_KEYS:
            shutil.move(str(src / name), str(keep_dir / name))
            decisions.append((name, "keep"))
        elif key in SKIP_KEYS:
            decisions.append((name, "skip"))
        else:
            continue
        save_log(log_path, decisions)
        i += 1

    cv2.destroyAllWindows()
    kept = sum(d == "keep" for _, d in decisions)
    print(f"Reviewed {len(decisions)}/{total}; kept {kept} (moved to {keep_dir}).")
    if len(decisions) == total:
        print(
            f"All frames reviewed. The rest stay in {src}; delete {LOG_NAME} there once you are done."
        )


if __name__ == "__main__":
    main()
