"""
Smart Face Recognition Attendance System - Main Launcher.
Automatically launches the modern Streamlit web dashboard.
"""

import subprocess
import sys
from pathlib import Path

if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    dashboard_path = base_dir / "dashboard.py"
    print("=" * 60)
    print("  LAUNCHING SMART FACE RECOGNITION ATTENDANCE SYSTEM")
    print("=" * 60)
    print(f"Loading dashboard at: {dashboard_path}")
    print("Starting Streamlit server on http://localhost:8501 ...\n")
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(dashboard_path)])
