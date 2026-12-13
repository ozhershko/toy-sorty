"""List the topics stored in the first RealSense .db3 recording."""

import sqlite3

from common import PROJECT_ROOT

# Pick the first .db3 file in the recordings folder
db3_files = sorted((PROJECT_ROOT / "depth_camera_record").glob("*.db3"))
if not db3_files:
    print("No .db3 files found in 'depth_camera_record' folder!")
else:
    first_file = db3_files[0]
    print(f"Inspecting: {first_file.name}\n")

    conn = sqlite3.connect(first_file)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, type FROM topics")
    for topic_id, name, msg_type in cursor.fetchall():
        print(f"ID: {topic_id} | Topic Name: {name} | Message Type: {msg_type}")
    conn.close()