"""List the topics stored in the first RealSense .db3 recording."""

import sqlite3

from common import RECORDINGS_DIR, list_recordings

db3_files = list_recordings()
if not db3_files:
    print(f"No .db3 files found under '{RECORDINGS_DIR}'!")
else:
    first_file = db3_files[0]
    print(f"Inspecting: {first_file.relative_to(RECORDINGS_DIR)}\n")

    conn = sqlite3.connect(first_file)
    cursor = conn.cursor()
    cursor.execute("SELECT id, name, type FROM topics")
    for topic_id, name, msg_type in cursor.fetchall():
        print(f"ID: {topic_id} | Topic Name: {name} | Message Type: {msg_type}")
    conn.close()
