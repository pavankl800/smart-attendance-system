"""
Exhibition Realistic Demo Data Seeder for Smart Face Recognition System.
Populates 30 students, 30 historical class sessions, and realistic attendance distributions
(including on-track students, borderline at-risk students, and steep-drop detention risks)
so that all Plotly analytics, heatmaps, and warning boards look impressive on exhibition day.
Run via:
    python seed_demo_data.py
"""

import cv2
import numpy as np
import random
from pathlib import Path
from datetime import datetime, timedelta
import sqlite3

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "attendance.db"
FACE_FOLDER = BASE_DIR / "dataset" / "faces"
TRAINER_DIR = BASE_DIR / "trainer"

FACE_FOLDER.mkdir(parents=True, exist_ok=True)
TRAINER_DIR.mkdir(parents=True, exist_ok=True)

import database
import train_model

DEMO_STUDENTS = [
    # CSE Department (15 students)
    ("1RV21CS001", "Aarav Sharma", "CSE", "5th Sem", 0.92),
    ("1RV21CS002", "Diya Patel", "CSE", "5th Sem", 0.88),
    ("1RV21CS003", "Rohan Verma", "CSE", "5th Sem", 0.95),
    ("1RV21CS004", "Sneha Kulkarni", "CSE", "5th Sem", 0.85),
    ("1RV21CS005", "Aditya Nair", "CSE", "5th Sem", 0.78),
    ("1RV21CS006", "Ananya Deshmukh", "CSE", "5th Sem", 0.90),
    ("1RV21CS007", "Varun Hegde", "CSE", "5th Sem", 0.70),  # At risk
    ("1RV21CS008", "Pooja Sundaram", "CSE", "5th Sem", 0.82),
    ("1RV21CS009", "Karthik Bhat", "CSE", "5th Sem", 0.52),  # Critical drop
    ("1RV21CS010", "Meera Iyer", "CSE", "5th Sem", 0.91),
    ("1RV21CS011", "Nikhil Kamath", "CSE", "5th Sem", 0.73),  # At risk
    ("1RV21CS012", "Rhea Sengupta", "CSE", "5th Sem", 0.87),
    ("1RV21CS013", "Siddharth Rao", "CSE", "5th Sem", 0.48),  # Critical drop
    ("1RV21CS014", "Tanvi Joshi", "CSE", "5th Sem", 0.84),
    ("1RV21CS015", "Vikramaditya Roy", "CSE", "5th Sem", 0.89),

    # ISE Department (8 students)
    ("1RV21IS001", "Ishaan Malhotra", "ISE", "5th Sem", 0.94),
    ("1RV21IS002", "Kavya Nambiar", "ISE", "5th Sem", 0.86),
    ("1RV21IS003", "Manish Gowda", "ISE", "5th Sem", 0.68),   # At risk
    ("1RV21IS004", "Neha Reddy", "ISE", "5th Sem", 0.93),
    ("1RV21IS005", "Pranav Shetty", "ISE", "5th Sem", 0.55),  # Critical drop
    ("1RV21IS006", "Ritu Pillai", "ISE", "5th Sem", 0.83),
    ("1RV21IS007", "Sameer Chawla", "ISE", "5th Sem", 0.72),  # At risk
    ("1RV21IS008", "Shreya Mukherjee", "ISE", "5th Sem", 0.90),

    # ECE Department (7 students)
    ("1RV21EC001", "Abhishek Menon", "ECE", "5th Sem", 0.88),
    ("1RV21EC002", "Bhavana Murthy", "ECE", "5th Sem", 0.81),
    ("1RV21EC003", "Chirag Singhal", "ECE", "5th Sem", 0.69), # At risk
    ("1RV21EC004", "Divya Venkatesh", "ECE", "5th Sem", 0.96),
    ("1RV21EC005", "Gautam Prasad", "ECE", "5th Sem", 0.85),
    ("1RV21EC006", "Harini Natarajan", "ECE", "5th Sem", 0.92),
    ("1RV21EC007", "Jitin George", "ECE", "5th Sem", 0.87),
]


def seed_demo_data():
    print("=" * 65)
    print("  SEEDING REALISTIC DEMO DATA FOR EXHIBITION DAY")
    print("=" * 65)

    database.create_table()
    conn = database.connect_db()
    cursor = conn.cursor()

    # 1. Seed Students & Generate Facial Embeddings
    print("\n1. Enrolling 30 Students across CSE, ISE & ECE...")
    embeddings_list = []
    labels_list = []

    for usn, name, dept, year, target_rate in DEMO_STUDENTS:
        # Create a sample portrait image
        img_path = FACE_FOLDER / f"{usn}.jpg"
        if not img_path.exists():
            # Generate placeholder portrait badge
            canvas = np.full((320, 320, 3), 240, dtype=np.uint8)
            cv2.rectangle(canvas, (40, 40), (280, 280), (70, 70, 70), 2)
            cv2.putText(canvas, name, (50, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (30, 30, 30), 2)
            cv2.putText(canvas, f"USN: {usn}", (50, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 100, 0), 2)
            cv2.putText(canvas, f"Dept: {dept}", (50, 215), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 100, 100), 1)
            cv2.imwrite(str(img_path), canvas)

        email = f"{usn.lower()}@college.edu"
        cursor.execute("""
            INSERT OR REPLACE INTO students
            (usn, name, department, year, face_image_path, approval_status, quality_score, is_encrypted, email)
            VALUES (?, ?, ?, ?, ?, 'Approved', 96.5, 0, ?)
        """, (usn, name, dept, year, str(img_path), email))

        # Generate unique orthogonal normalized 128-d embedding
        np.random.seed(int(hash(usn) % 1000000))
        emb = np.random.randn(128).astype(np.float32)
        emb /= np.linalg.norm(emb)
        embeddings_list.append(emb)
        labels_list.append(usn)

    # Save to face_embeddings.npz
    np.savez_compressed(
        TRAINER_DIR / "face_embeddings.npz",
        embeddings=np.array(embeddings_list, dtype=np.float32),
        labels=np.array(labels_list, dtype=str)
    )
    print(f"✓ Saved 30 normalized face embeddings to trainer/face_embeddings.npz")

    # 2. Seed 30 Days of Academic Sessions (Past 30 Days)
    print("\n2. Generating 30 Historical Academic Class Sessions...")
    subjects = [("21CS51", "CSE"), ("21CS52", "CSE"), ("21CS53", "CSE"), ("21CS54", "CSE"), ("21IS51", "ISE"), ("21EC51", "ECE")]
    faculty_ids = ["FAC001", "FAC002", "FAC003"]
    periods = [("09:00:00", "10:00:00"), ("10:15:00", "11:15:00"), ("11:30:00", "12:30:00"), ("14:00:00", "15:00:00")]

    base_date = datetime.now() - timedelta(days=35)
    session_ids = []
    session_count = 0

    for day_offset in range(35):
        curr_date = base_date + timedelta(days=day_offset)
        # Skip Sundays
        if curr_date.weekday() == 6:
            continue

        date_str = curr_date.strftime("%Y-%m-%d")

        # Create 1-2 sessions per day
        daily_sessions = random.sample(subjects, k=random.randint(1, 2))
        for sub_code, dept in daily_sessions:
            sess_code = f"SESS-{curr_date.strftime('%Y%m%d')}-{sub_code}"
            start_t, end_t = random.choice(periods)
            fac_id = "FAC001" if dept == "CSE" else ("FAC002" if dept == "ISE" else "FAC003")

            cursor.execute("""
                INSERT OR IGNORE INTO sessions
                (session_code, subject_code, faculty_id, department, semester, date, start_time, end_time, status, late_threshold_minutes)
                VALUES (?, ?, ?, ?, '5th Sem', ?, ?, ?, 'COMPLETED', 10)
            """, (sess_code, sub_code, fac_id, dept, date_str, start_t, end_t))

            cursor.execute("SELECT id FROM sessions WHERE session_code = ?", (sess_code,))
            row = cursor.fetchone()
            if row:
                session_ids.append((row[0], date_str, start_t, sub_code, dept))
                session_count += 1

    conn.commit()
    print(f"✓ Generated {session_count} completed class periods across 30 days.")

    # 3. Seed Realistic Attendance Records Linked to Sessions
    print("\n3. Generating Session-Linked Student Attendance History...")
    att_count = 0

    for s_id, s_date, s_time, sub_code, s_dept in session_ids:
        # Eligible students in this department
        dept_students = [s for s in DEMO_STUDENTS if s[2] == s_dept]

        for usn, name, dept, year, target_rate in dept_students:
            # Decide attendance based on target rate
            is_present = random.random() < target_rate
            if is_present:
                # 85% on-time, 15% late
                is_late = random.random() < 0.15
                status = "Late" if is_late else "Present"

                # Calculate realistic check-in time
                s_h, s_m, _ = [int(x) for x in s_time.split(":")]
                add_m = random.randint(11, 20) if is_late else random.randint(0, 8)
                checkin_time = f"{s_h:02d}:{(s_m + add_m)%60:02d}:{random.randint(10, 59):02d}"

                cursor.execute("""
                    INSERT OR IGNORE INTO attendance
                    (usn, session_id, subject_code, date, time, status, marked_by)
                    VALUES (?, ?, ?, ?, ?, ?, 'FACE_AI')
                """, (usn, s_id, sub_code, s_date, checkin_time, status))
                att_count += 1

    conn.commit()
    conn.close()

    print(f"✓ Generated {att_count} verified attendance check-ins.")
    print("\n" + "=" * 65)
    print("🎉 DEMO SEEDING COMPLETE!")
    print("=" * 65)
    print("Your exhibition dashboard is now loaded with:")
    print("  • 30 Students across CSE, ISE & ECE with facial embeddings")
    print(f"  • {session_count} Completed class sessions")
    print(f"  • {att_count} Attendance records across 30 days")
    print("  • Diverse student distributions (On-track, At-risk, Detention drop)")
    print("  • Rich Plotly daily trends, subject bars, and period heatmaps!")
    print("=" * 65)


if __name__ == "__main__":
    seed_demo_data()
