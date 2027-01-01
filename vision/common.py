"""Shared helpers for the toy-sorter vision scripts: paths, splits, labels, IoU, and run guards."""

from __future__ import annotations

import ast
import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

# Local, git-ignored folders (see the directory map in CLAUDE.md).
DATA_DIR = PROJECT_ROOT / "data"  # recordings, frames, datasets, auto-labels
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"  # training runs, baselines, pretrained weights
RUNS_DIR = EXPERIMENTS_DIR / "runs"

# Raw RealSense bags, one subfolder per recording session/content (e.g. camera_records_lego/).
RECORDINGS_DIR = DATA_DIR / "depth_camera_record"

# Decision thresholds for the Reject Option.
SORT_THRESHOLD = 0.85
UNSORTED_MIN_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50

# Folders that hold finished experiments and must never be overwritten.
PROTECTED_DIRS = [
    RUNS_DIR / "v1_49imgs",
    EXPERIMENTS_DIR / "results_baseline",
]

# Video-level split: frames from one recording never appear in two splits.
# Within each 2026-12-15 session the toy count grows from the first video to the last, so valid/test
# videos are spread across the session (few, medium and many toys) instead of taken from its end,
# and train always keeps the most crowded video. Run extract_frames.py --list for the bag mapping.
_LEGO = range(0, 24)  # vid00-vid23, camera_records_lego (2026-11-24); split used by dataset_v1
_CUBES = range(24, 41)  # vid24-vid40, camera_records_cubes
_MIXED = range(41, 56)  # vid41-vid55, camera_records_lego_and_cubes
_NO_TOY = range(56, 58)  # vid56-vid57, camera_records_no_toy

_VALID = {*range(17, 21), 27, 34, 37, 45, 52}
_TEST = {*range(21, 24), 30, 39, 48, 54, 57}
_ALL = {*_LEGO, *_CUBES, *_MIXED, *_NO_TOY}

VIDEO_SPLITS: dict[str, frozenset[int]] = {
    "train": frozenset(_ALL - _VALID - _TEST),
    "valid": frozenset(_VALID),
    "test": frozenset(_TEST),
}

_VIDEO_RE = re.compile(r"vid(\d{2})_frame(\d{4})")


def resolve(path: str | Path) -> Path:
    """Resolve a path relative to the project root unless it is already absolute."""
    path = Path(path)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def assert_safe_output(path: Path) -> None:
    """Refuse to write into an existing folder that lives inside a protected experiment.

    New subfolders inside a protected run (e.g. ``v1_49imgs/custom_test_eval_fixed``) are allowed,
    but any folder that already exists there, or the protected folder itself, is rejected.
    """
    path = path.resolve()
    for protected in PROTECTED_DIRS:
        protected = protected.resolve()
        inside = path == protected or protected in path.parents
        if inside and path.exists():
            raise FileExistsError(
                f"Refusing to write into protected existing folder: {path}\n"
                "Pick a new output folder / run name instead."
            )


def frame_key(name: str) -> str | None:
    """Return the original 'vidNN_frameNNNN' key from an extracted or Roboflow-renamed filename."""
    match = _VIDEO_RE.search(name)
    return f"vid{match.group(1)}_frame{match.group(2)}" if match else None


def video_index(name: str) -> int | None:
    """Return the integer video index NN from a filename containing 'vidNN_'."""
    match = _VIDEO_RE.search(name)
    return int(match.group(1)) if match else None


def split_for_video(vid_idx: int) -> str:
    """Return the split ('train' / 'valid' / 'test') a video index belongs to."""
    for split, indices in VIDEO_SPLITS.items():
        if vid_idx in indices:
            return split
    raise ValueError(f"Video index {vid_idx} is not assigned to any split.")


def list_recordings(recordings_dir: Path = RECORDINGS_DIR) -> list[Path]:
    """List every .db3 bag under the recordings folder, in global video-index order.

    The position in this list is the video index NN used in 'vidNN_frameNNNN' frame names.
    Bags are sorted by file name only (a YYYYMMDD_HHMMSS timestamp), never by subfolder, so
    moving bags between subfolders does not renumber them, and new recordings get new,
    higher indices. Never add a bag whose timestamp is older than an existing one.
    """
    return sorted(recordings_dir.rglob("*.db3"), key=lambda p: p.name)


def list_images(directory: Path) -> list[Path]:
    """List image files in a directory, sorted by name."""
    return sorted(p for p in directory.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def parse_yolo_row(values: list[float]) -> tuple[int, float, float, float, float] | None:
    """Convert one YOLO label row to (cls, x1, y1, x2, y2) in normalized coordinates.

    Supports both detection rows ``cls xc yc w h`` and segmentation/polygon rows
    ``cls x1 y1 x2 y2 ... xn yn`` (polygon -> tight axis-aligned bounding box).
    """
    if len(values) < 5:
        return None
    cls = int(values[0])
    coords = values[1:]
    if len(coords) == 4:
        xc, yc, w, h = coords
        x1, y1, x2, y2 = xc - w / 2.0, yc - h / 2.0, xc + w / 2.0, yc + h / 2.0
    else:
        if len(coords) % 2 != 0:
            return None
        xs, ys = coords[0::2], coords[1::2]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    clamp = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    return cls, clamp(x1), clamp(y1), clamp(x2), clamp(y2)


def load_yolo_labels(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, list[float]]]:
    """Load ground truth as (class id, pixel [x1, y1, x2, y2]) pairs (box or polygon format)."""
    labels: list[tuple[int, list[float]]] = []
    if not label_path.exists():
        return labels
    for line in label_path.read_text().strip().splitlines():
        parsed = parse_yolo_row([float(v) for v in line.split()])
        if parsed is None:
            continue
        cls, x1, y1, x2, y2 = parsed
        labels.append((cls, [x1 * img_w, y1 * img_h, x2 * img_w, y2 * img_h]))
    return labels


def load_yolo_gt(label_path: Path, img_w: int, img_h: int) -> list[list[float]]:
    """Load ground-truth boxes without their class (class-agnostic; used by the COCO baseline)."""
    return [box for _, box in load_yolo_labels(label_path, img_w, img_h)]


def read_class_names(data_yaml: Path) -> list[str]:
    """Read the class list from a Roboflow data.yaml without PyYAML.

    Roboflow writes it on one line, e.g. ``names: ['Lego tile', 'cube']``.
    """
    match = re.search(r"^names:\s*(\[.*\])\s*$", data_yaml.read_text(), re.MULTILINE)
    if match is None:
        raise ValueError(f"Could not read the 'names: [...]' line of {data_yaml}")
    return [str(n) for n in ast.literal_eval(match.group(1))]


def compute_iou(box_a: list[float], box_b: list[float]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] boxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def greedy_match(
    pred_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    iou_threshold: float = IOU_THRESHOLD,
) -> tuple[list[bool], list[float]]:
    """Match predictions (already sorted by descending confidence) to GT one-to-one.

    Returns, per prediction, whether it is a true positive and its best IoU with any unmatched GT.
    """
    matched_gt: set[int] = set()
    is_tp: list[bool] = []
    best_ious: list[float] = []
    for p_box in pred_boxes:
        best_iou, best_idx = 0.0, -1
        for idx, g_box in enumerate(gt_boxes):
            if idx in matched_gt:
                continue
            iou = compute_iou(p_box, g_box)
            if iou > best_iou:
                best_iou, best_idx = iou, idx
        hit = best_idx != -1 and best_iou >= iou_threshold
        if hit:
            matched_gt.add(best_idx)
        is_tp.append(hit)
        best_ious.append(best_iou)
    return is_tp, best_ious
