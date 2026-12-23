"""
Automated Test Suite for Smart Face Recognition Attendance System - Phase 4.
Run this script to verify all Phase 4 analytics, reports & alert features:
    python test_phase4.py
"""

import sys
import os
import time
import sqlite3
import pandas as pd
from pathlib import Path

# Set up paths
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import database
import analytics


def print_header(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def test_1_plotly_visualizations_engine():
    print_header("TEST 1: Interactive Plotly Visualizations Generation")

    # 1. Daily Trend Chart
    fig_trend = analytics.create_daily_trend_chart()
    assert fig_trend is not None, "Daily trend figure is None!"
    assert hasattr(fig_trend, "to_dict"), "Invalid Plotly Figure object!"
    print(f"  ✓ Daily attendance trend chart generated successfully ({fig_trend.layout.title.text})")

    # 2. Subject Comparison Chart
    fig_subj = analytics.create_subject_comparison_chart()
    assert fig_subj is not None, "Subject comparison figure is None!"
    print(f"  ✓ Subject-wise volume comparison chart generated ({fig_subj.layout.title.text})")

    # 3. Department Share Donut Chart
    fig_dept = analytics.create_department_pie_chart()
    assert fig_dept is not None, "Department pie figure is None!"
    print(f"  ✓ Department distribution chart generated ({fig_dept.layout.title.text})")

    # 4. Weekday vs Period Hour Heatmap
    fig_heat = analytics.create_weekday_hour_heatmap()
    assert fig_heat is not None, "Heatmap figure is None!"
    print(f"  ✓ Weekday vs period hour density heatmap generated ({fig_heat.layout.title.text})")

    return True


def test_2_at_risk_students_detection():
    print_header("TEST 2: At-Risk Students (< 75%) Detection & Deficit Recovery")

    test_usn = "TEST_P4_RISK"
    test_photo = BASE_DIR / "dataset" / "faces" / f"{test_usn}.jpg"
    test_photo.write_bytes(b"DUMMY_PHOTO_BYTES")

    # Register student with CSE department
    database.add_student("At Risk Student", test_usn, "CSE", "5th Sem", str(test_photo), approval_status="Approved", email="risk_student@college.edu")

    # Seed 10 completed sessions for CSE department
    conn = database.connect_db()
    cursor = conn.cursor()
    for i in range(1, 11):
        sess_code = f"SESS_TEST_P4_{i}"
        cursor.execute("""
            INSERT OR IGNORE INTO sessions (session_code, subject_code, faculty_id, department, semester, date, start_time, status)
            VALUES (?, '21CS51', 'FAC001', 'CSE', '5th Sem', '2026-11-01', '09:00:00', 'COMPLETED')
        """, (sess_code,))
    conn.commit()

    # Mark attendance for ONLY 4 out of 10 sessions (40% attendance, well below 75%)
    cursor.execute("SELECT id FROM sessions WHERE department = 'CSE' AND status = 'COMPLETED' LIMIT 4")
    sess_ids = [r[0] for r in cursor.fetchall()]
    for s_id in sess_ids:
        cursor.execute("""
            INSERT OR IGNORE INTO attendance (usn, session_id, subject_code, date, time, status, marked_by)
            VALUES (?, ?, '21CS51', '2026-11-01', '09:05:00', 'Present', 'TEST')
        """, (test_usn, s_id))
    conn.commit()
    conn.close()

    # Query at-risk students
    at_risk_df = database.get_at_risk_students(min_pct=75.0)
    assert not at_risk_df.empty, "At-risk student not detected in query!"

    risk_match = at_risk_df[at_risk_df["USN"] == test_usn]
    assert not risk_match.empty, f"Student {test_usn} not flagged as at-risk!"

    record = risk_match.iloc[0]
    print(f"  ✓ At-risk student identified: {record['Name']} ({record['USN']})")
    print(f"  ✓ Attendance: {record['Attendance %']}% (< 75.0% threshold)")
    print(f"  ✓ Consecutive classes needed to recover: {record['Classes Needed for 75%']}")
    assert record["Classes Needed for 75%"] > 0, "Classes needed should be positive for deficit!"

    return True


def test_3_predictive_drop_trend_analysis():
    print_header("TEST 3: Predictive Attendance Trajectory Analysis")

    test_usn = "TEST_P4_RISK"

    # Add historical attendance records simulating a steep downward drop
    # First half (5 classes): 100% Present
    # Second half (5 classes): 0% Absent
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM attendance WHERE usn = ?", (test_usn,))

    dates = ["2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05", "2026-10-06"]
    # Mark first 3 present, last 3 absent/none
    for d in dates[:3]:
        cursor.execute("INSERT INTO attendance (usn, date, time, status) VALUES (?, ?, '09:00:00', 'Present')", (test_usn, d))
    for d in dates[3:]:
        cursor.execute("INSERT INTO attendance (usn, date, time, status) VALUES (?, ?, '09:00:00', 'Absent')", (test_usn, d))
    conn.commit()
    conn.close()

    trend = database.get_student_predictive_trend(test_usn)
    print(f"  ✓ Historical analysis: Earlier rate: {trend['first_rate']}%, Recent rate: {trend['recent_rate']}%")
    print(f"  ✓ Trajectory Delta: {trend['delta_pct']}% ({trend['trend']})")
    print(f"  ✓ Status Flag: {trend['status_label']}")
    assert trend["is_dropping"], "Trend should flag attendance as dropping!"

    return True


def test_4_data_export_engine():
    print_header("TEST 4: Excel (.xlsx) and CSV Multi-Format Export Engine")

    # Fetch data
    df = database.export_attendance_records()
    assert isinstance(df, pd.DataFrame), "Export records must return a DataFrame!"

    # 1. Test CSV Export
    csv_bytes = analytics.export_dataframe_to_csv(df)
    assert len(csv_bytes) > 0, "CSV bytes output is empty!"
    assert b"USN" in csv_bytes or b"Student_Name" in csv_bytes, "CSV missing expected headers!"
    print(f"  ✓ Generated valid UTF-8 CSV export ({len(csv_bytes)} bytes)")

    # 2. Test Excel (.xlsx) Export
    excel_bytes = analytics.export_dataframe_to_excel(df)
    assert len(excel_bytes) > 0, "Excel bytes output is empty!"
    # An openpyxl xlsx file starts with ZIP header b'PK\x03\x04'
    assert excel_bytes[:4] == b"PK\x03\x04", "Invalid Excel workbook binary signature!"
    print(f"  ✓ Generated formatted Microsoft Excel (.xlsx) workbook ({len(excel_bytes)} bytes)")

    return True


def test_5_automated_email_alert_dispatcher():
    print_header("TEST 5: Automated SMTP Email Alerts & Audit Trail")

    test_usn = "TEST_P4_RISK"
    student = database.get_student_by_usn(test_usn)

    # Test email dispatch in simulated delivery mode
    ok, msg = analytics.send_low_attendance_email(
        student_name=student["name"],
        student_email=student.get("email", "student@college.edu"),
        usn=test_usn,
        current_pct=40.0,
        needed_classes=5
    )
    assert ok, f"Email dispatch failed: {msg}"
    print(f"  ✓ Dispatcher executed: {msg}")

    # Verify audit log
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT actor, action, target_id, details
        FROM audit_log
        WHERE action IN ('EMAIL_ALERT_SENT', 'EMAIL_ALERT_SIMULATED') AND target_id = ?
        ORDER BY id DESC LIMIT 1
    """, (test_usn,))
    row = cursor.fetchone()
    conn.close()

    assert row is not None, "Audit trail missing for email alert dispatch!"
    print(f"  ✓ Audit log recorded: [{row[0]}] {row[1]} -> {row[3]}")

    # Clean up test student
    database.delete_student_data(test_usn, actor="TEST_RUNNER")
    return True


def run_all_tests():
    print("\n" + "#" * 65)
    print("  SMART FACE RECOGNITION ATTENDANCE SYSTEM - PHASE 4 TEST SUITE")
    print("#" * 65)

    try:
        test_1_plotly_visualizations_engine()
        test_2_at_risk_students_detection()
        test_3_predictive_drop_trend_analysis()
        test_4_data_export_engine()
        test_5_automated_email_alert_dispatcher()

        print("\n" + "=" * 65)
        print("  🎉 ALL PHASE 4 TESTS PASSED SUCCESSFULLY! (5/5)")
        print("=" * 65)
        print("\nAnalytics, Plotly visual charts, and alert engines are fully operational!")
        return 0
    except AssertionError as err:
        print("\n" + "!" * 65)
        print(f"  ❌ TEST FAILED: {err}")
        print("!" * 65)
        return 1
    except Exception as ex:
        print("\n" + "!" * 65)
        print(f"  ❌ UNEXPECTED ERROR: {ex}")
        print("!" * 65)
        return 1


if __name__ == "__main__":
    exit_code = run_all_tests()
    sys.exit(exit_code)
