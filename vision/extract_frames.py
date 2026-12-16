"""Extract sharp RGB frames from RealSense ROS 2 .db3 bags into <out>/vidNN_frameNNNN.jpg.

Video indices NN are global over every bag under data/depth_camera_record/ (see common.list_recordings),
so extracting only some subfolders still gives each frame its permanent name.

Examples:
    python vision/extract_frames.py --list
    python vision/extract_frames.py --folders camera_records_cubes camera_records_lego_and_cubes \
        camera_records_no_toy --blur-threshold 25 --out data/extracted_images_2026-12-15
"""

from __future__ import annotations

import argparse
import sqlite3

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from common import RECORDINGS_DIR, list_recordings, resolve

COLOR_TOPIC = "/device_0/sensor_1/Color_0/image/data"
SAMPLE_EVERY_N = 2  # Extract every 2nd frame (~3 FPS out of 6 FPS)
BLUR_THRESHOLD = 80.0  # V1 value (textured workbench). Plain scenes score lower: use --blur-threshold 25.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--list", action="store_true", help="Print the vidNN -> bag mapping and exit")
    parser.add_argument(
        "--folders", nargs="*", default=None, help="Subfolders of data/depth_camera_record/ to extract (default: all)"
    )
    parser.add_argument("--out", help="New output folder (must not exist)")
    parser.add_argument(
        "--blur-threshold",
        type=float,
        default=BLUR_THRESHOLD,
        help="Drop frames whose Laplacian variance is below this (scene-dependent; 25 for 2026-12-15)",
    )
    return parser.parse_args()


def is_blurry(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> bool:
    """Return True if the image variance of Laplacian is below threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def main() -> None:
    args = parse_args()
    all_bags = list_recordings()

    if args.list:
        for vid_idx, db3_path in enumerate(all_bags):
            print(f"vid{vid_idx:02d}  {db3_path.relative_to(RECORDINGS_DIR)}")
        return

    if not args.out:
        raise SystemExit("--out is required (a new folder; data/extracted_images/ is the cleaned V1 set).")
    out_dir = resolve(args.out)
    if out_dir.exists():
        raise FileExistsError(f"Output folder already exists: {out_dir}")

    known = {p.parent.name for p in all_bags}
    if args.folders:
        unknown = set(args.folders) - known
        if unknown:
            raise SystemExit(f"Unknown folders {sorted(unknown)}; available: {sorted(known)}")
    jobs = [(i, p) for i, p in enumerate(all_bags) if not args.folders or p.parent.name in args.folders]

    try:
        typestore = get_typestore(Stores.LATEST)
    except AttributeError:
        typestore = get_typestore(Stores.ROS2_HUMBLE)

    out_dir.mkdir(parents=True)

    for n, (vid_idx, db3_path) in enumerate(jobs, start=1):
        conn = sqlite3.connect(db3_path)
        cursor = conn.cursor()

        cursor.execute("SELECT id, type FROM topics WHERE name = ?", (COLOR_TOPIC,))
        topic_row = cursor.fetchone()
        if not topic_row:
            print(f"Skipping {db3_path.name}: topic '{COLOR_TOPIC}' not found.")
            conn.close()
            continue

        topic_id, msg_type = topic_row
        cursor.execute(
            "SELECT timestamp, data FROM messages WHERE topic_id = ? ORDER BY timestamp ASC",
            (topic_id,),
        )

        frame_idx = 0
        saved_count = 0
        for _, raw_data in cursor:
            if frame_idx % SAMPLE_EVERY_N == 0:
                msg = typestore.deserialize_cdr(raw_data, msg_type)
                encoding = getattr(msg, "encoding", "").lower()

                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, -1)
                if encoding == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif encoding in ("yuyv", "yuv422_yuy2"):
                    img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUY2)

                if img is not None and not is_blurry(img, args.blur_threshold):
                    out_file = out_dir / f"vid{vid_idx:02d}_frame{saved_count:04d}.jpg"
                    cv2.imwrite(str(out_file), img)
                    saved_count += 1

            frame_idx += 1

        conn.close()
        rel = db3_path.relative_to(RECORDINGS_DIR)
        print(f"[{n}/{len(jobs)}] vid{vid_idx:02d} {rel} -> saved {saved_count} images.")


if __name__ == "__main__":
    main()
