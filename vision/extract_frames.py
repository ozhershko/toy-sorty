"""Extract sharp RGB frames from RealSense ROS 2 .db3 bags into extracted_images/vidNN_frameNNNN.jpg."""

import sqlite3
from pathlib import Path
import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from common import PROJECT_ROOT

COLOR_TOPIC = "/device_0/sensor_1/Color_0/image/data"
RECORDINGS_DIR = PROJECT_ROOT / "depth_camera_record"
OUTPUT_DIR = PROJECT_ROOT / "extracted_images"
SAMPLE_EVERY_N = 2  # Extract every 2nd frame (~3 FPS out of 6 FPS)
BLUR_THRESHOLD = 80.0  # Lower value allows slightly softer images


def is_blurry(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> bool:
    """Return True if the image variance of Laplacian is below threshold."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var() < threshold


def main() -> None:
    try:
        typestore = get_typestore(Stores.LATEST)
    except AttributeError:
        typestore = get_typestore(Stores.ROS2_HUMBLE)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    db3_files = sorted(RECORDINGS_DIR.glob("*.db3"))

    for vid_idx, db3_path in enumerate(db3_files):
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
        for _, raw_data in cursor.fetchall():
            if frame_idx % SAMPLE_EVERY_N == 0:
                msg = typestore.deserialize_cdr(raw_data, msg_type)
                encoding = getattr(msg, "encoding", "").lower()

                img = np.frombuffer(msg.data, dtype=np.uint8).reshape(
                    msg.height, msg.width, -1
                )
                if encoding == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                elif encoding in ("yuyv", "yuv422_yuy2"):
                    img = cv2.cvtColor(img, cv2.COLOR_YUV2BGR_YUY2)

                if img is not None and not is_blurry(img):
                    out_file = OUTPUT_DIR / f"vid{vid_idx:02d}_frame{saved_count:04d}.jpg"
                    cv2.imwrite(str(out_file), img)
                    saved_count += 1

            frame_idx += 1

        conn.close()
        print(f"[{vid_idx + 1}/{len(db3_files)}] {db3_path.name} -> saved {saved_count} images.")


if __name__ == "__main__":
    main()