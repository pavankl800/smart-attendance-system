"""
Data Reset Utility for Smart Face Recognition Attendance System.
Safely clears student registrations, attendance logs, audit logs,
captured face photos, and trained embeddings for fresh testing.
Preserves default administrative credentials (admin / Admin@123).
"""

import sqlite3
from pathlib import Path
from database import DB_PATH, BASE_DIR, hash_password, create_table
from datetime import datetime

FACE_FOLDER = BASE_DIR / "dataset" / "faces"
EMBEDDINGS_FILE = BASE_DIR / "trainer" / "face_embeddings.npz"

print("=" * 60)
print("⚠️  CAUTION: SYSTEM DATA RESET UTILITY")
print("=" * 60)
print("This operation will permanently erase:")
print("  1. All student registrations")
print("  2. All attendance history")
print("  3. All student face photographs in dataset/faces/")
print("  4. Face recognition embeddings (trainer/face_embeddings.npz)")
print("  5. Audit log records")
print("\nAdmin credentials will be reset to default: 'admin' / 'Admin@123'.")
print("=" * 60)

confirmation = input("\nType DELETE to proceed with full reset: ")

if confirmation.strip() != "DELETE":
    print("Reset cancelled. No files or database records were modified.")
    raise SystemExit

print("\nStarting project reset...")

# 1. Reset Database Records
conn = sqlite3.connect(DB_PATH)
try:
    cursor = conn.cursor()
    cursor.execute("DELETE FROM attendance")
    cursor.execute("DELETE FROM students")
    cursor.execute("DELETE FROM audit_log")

    # Clear SQLite sequence counters
    try:
        cursor.execute("DELETE FROM sqlite_sequence WHERE name IN ('attendance', 'audit_log')")
    except sqlite3.Error:
        pass

    # Reset admin user to default
    cursor.execute("DELETE FROM admin_users")
    default_pwd_hash, salt = hash_password("Admin@123")
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute("""
        INSERT INTO admin_users (
            username, password_hash, salt, failed_attempts,
            locked_until, created_at, updated_at
        ) VALUES ('admin', ?, ?, 0, NULL, ?, ?)
    """, (default_pwd_hash, salt, now_str, now_str))

    conn.commit()
    print("✓ SQLite database cleared and reset.")
    print("✓ Default admin restored (admin / Admin@123).")
finally:
    conn.close()

# 2. Delete Student Photographs
deleted_photos = 0
if FACE_FOLDER.exists():
    for file_path in FACE_FOLDER.iterdir():
        if file_path.is_file() and file_path.suffix.lower() in [".jpg", ".jpeg", ".png"]:
            try:
                file_path.unlink()
                deleted_photos += 1
            except Exception as e:
                print(f"Could not delete {file_path.name}: {e}")

print(f"✓ Removed {deleted_photos} student photograph(s).")

# 3. Delete Saved Face Embeddings
if EMBEDDINGS_FILE.exists():
    try:
        EMBEDDINGS_FILE.unlink()
        print("✓ Removed face_embeddings.npz.")
    except Exception as e:
        print(f"Could not delete embeddings file: {e}")

print("\n🎉 Project reset successfully! All systems are ready for a clean start.")
