"""
Cleanup Utility for Smart Face Recognition System.
Archives or removes legacy prototype files (main.py, camera_test.py, haarcascade_frontalface_default.xml)
to maintain a clean, professional project structure for exhibition day.
"""

import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
ARCHIVE_DIR = BASE_DIR / "legacy_archive"
ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

OBSOLETE_FILES = [
    "main.py",
    "camera_test.py",
    "haarcascade_frontalface_default.xml"
]


def cleanup_project():
    print("=" * 60)
    print("  CLEANING UP LEGACY / OBSOLETE FILES")
    print("=" * 60)

    moved = 0
    for filename in OBSOLETE_FILES:
        target = BASE_DIR / filename
        if target.exists():
            dest = ARCHIVE_DIR / filename
            try:
                shutil.move(str(target), str(dest))
                print(f"  ✓ Moved '{filename}' -> legacy_archive/{filename}")
                moved += 1
            except Exception as e:
                print(f"  Could not move {filename}: {e}")
        else:
            print(f"  - '{filename}' already cleaned up.")

    print(f"\nCompleted cleanup. {moved} legacy file(s) safely archived in legacy_archive/.")
    print("Project root directory is now clean, modular, and demo-ready!\n")


if __name__ == "__main__":
    cleanup_project()
