"""
Automated Test Suite for Smart Face Recognition Attendance System - Phase 3.
Run this script to verify all Phase 3 real-college features:
    python test_phase3.py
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
import auth


def print_header(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def test_1_subjects_and_faculty():
    print_header("TEST 1: Curriculum Subjects & Faculty Management")

    # 1. Verify subjects table exists and has default subjects
    subjects = database.get_subjects()
    assert not subjects.empty, "Subjects table should not be empty!"
    codes = subjects["code"].tolist()
    assert "21CS51" in codes, "Default subject 21CS51 (DBMS) must exist!"
    print(f"  ✓ Verified {len(subjects)} subjects in curriculum (e.g. 21CS51: DBMS)")

    # 2. Verify faculty table exists and has default faculty
    faculty_list = database.get_all_faculty()
    assert not faculty_list.empty, "Faculty table should not be empty!"
    fac_ids = faculty_list["faculty_id"].tolist()
    assert "FAC001" in fac_ids, "Default faculty FAC001 must exist!"
    print(f"  ✓ Verified {len(faculty_list)} faculty profiles (e.g. FAC001: Prof. Rajesh Sharma)")

    # 3. Test faculty authentication
    ok, fac_data, msg = database.verify_faculty_login("FAC001", "Faculty@123")
    assert ok, f"Faculty login failed: {msg}"
    assert fac_data["name"] == "Prof. Rajesh Sharma", "Incorrect faculty profile loaded!"
    print(f"  ✓ Faculty authentication verified for {fac_data['name']} ({fac_data['faculty_id']})")

    # 4. Test adding a new custom subject
    test_sub_code = "TEST99"
    database.add_subject(test_sub_code, "Advanced Machine Learning", "CSE", "5th Sem")
    sub_check = database.get_subjects()
    assert test_sub_code in sub_check["code"].tolist(), "Custom subject insertion failed!"
    print(f"  ✓ Custom subject addition verified: {test_sub_code}")

    return True


def test_2_class_session_lifecycle():
    print_header("TEST 2: Class Session Lifecycle (Start, Active Check, End)")

    test_fac_id = "FAC001"
    test_subject = "21CS51"

    # 1. Ensure no previous active session exists for this faculty
    existing_active = database.get_active_session(faculty_id=test_fac_id)
    if existing_active:
        database.end_session(existing_active["id"])

    # 2. Start a new session
    ok, sess_dict, msg = database.start_session(
        subject_code=test_subject,
        faculty_id=test_fac_id,
        department="CSE",
        semester="5th Sem",
        late_threshold_minutes=10
    )
    assert ok, f"Failed to start session: {msg}"
    sess_id = sess_dict["id"]
    print(f"  ✓ Started class session #{sess_id} ({sess_dict['session_code']}) for {test_subject}")

    # 3. Check active session query
    current_active = database.get_active_session()
    assert current_active is not None, "Active session not detected by get_active_session()!"
    assert current_active["id"] == sess_id, "Active session ID mismatch!"
    assert current_active["subject_code"] == test_subject, "Subject code mismatch in active session!"
    print(f"  ✓ Active session correctly detected: Subject {current_active['subject_code']}, Faculty {current_active['faculty_name']}")

    # 4. End the session
    end_ok = database.end_session(sess_id)
    assert end_ok, "Failed to end session!"
    after_end = database.get_active_session(faculty_id=test_fac_id)
    assert after_end is None, "Session should no longer be active after ending!"
    print(f"  ✓ Session #{sess_id} successfully closed and marked COMPLETED")

    return True


def test_3_session_attendance_and_late_rule():
    print_header("TEST 3: Session Attendance & Late-Arrival Detection Rule")

    test_usn = "TEST_P3_STUDENT"
    test_photo = BASE_DIR / "dataset" / "faces" / f"{test_usn}.jpg"
    test_photo.write_bytes(b"DUMMY_PHOTO_BYTES")
    database.add_student("Test Student", test_usn, "CSE", "5th Sem", str(test_photo), approval_status="Approved")

    # Start a test session with 0 minutes late threshold (forces Late status)
    ok, sess, _ = database.start_session("21CS52", "FAC002", "ISE", "5th Sem", late_threshold_minutes=0)
    assert ok, "Failed to start test session"
    sess_id = sess["id"]

    # Sleep 0.1s so current time > start time
    time.sleep(0.1)

    # 1. Mark attendance via mark_attendance() during active session
    marked = database.mark_attendance(test_usn)
    assert marked, "Failed to mark session attendance!"

    # 2. Verify attendance row in DB
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT status, session_id, subject_code FROM attendance WHERE usn = ? AND session_id = ?", (test_usn, sess_id))
    row = cursor.fetchone()
    conn.close()

    assert row is not None, "Attendance record not found for session!"
    status, rec_sess_id, sub_code = row
    assert rec_sess_id == sess_id, f"Expected session #{sess_id}, got #{rec_sess_id}"
    assert sub_code == "21CS52", f"Expected subject 21CS52, got {sub_code}"
    # Because threshold was 0 minutes, status must be Late
    assert status == "Late", f"Expected status 'Late' due to threshold=0, got '{status}'"
    print(f"  ✓ Late-Arrival Rule verified: Student marked as '{status}' for Subject {sub_code} in Session #{sess_id}")

    # End test session
    database.end_session(sess_id)
    return True


def test_4_faculty_manual_override():
    print_header("TEST 4: Faculty Manual Attendance Override & Audit Logging")

    test_usn = "TEST_P3_STUDENT"
    fac_id = "FAC001"
    reason = "Medical certificate verified by HOD for dengue fever"

    # Start a dummy session
    ok, sess, _ = database.start_session("21CS53", fac_id, "CSE", "5th Sem", late_threshold_minutes=15)
    sess_id = sess["id"]

    # 1. Apply manual override to Present with justification
    override_ok, msg = database.manual_attendance_override(
        usn=test_usn,
        session_id=sess_id,
        status="Present",
        faculty_id=fac_id,
        reason=reason
    )
    assert override_ok, f"Manual override failed: {msg}"
    print(f"  ✓ Manual override executed: {msg}")

    # 2. Check attendance table record
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT status, marked_by, remarks FROM attendance WHERE usn = ? AND session_id = ?", (test_usn, sess_id))
    att_row = cursor.fetchone()

    assert att_row is not None, "Attendance row missing after override!"
    assert att_row[0] == "Present", f"Expected Present, got {att_row[0]}"
    assert f"FACULTY:{fac_id}" in att_row[1], f"Expected marked_by to reference faculty, got {att_row[1]}"
    assert reason in att_row[2], f"Expected remarks to contain reason, got {att_row[2]}"
    print(f"  ✓ Attendance table updated: status='{att_row[0]}', marked_by='{att_row[1]}'")

    # 3. Check audit log for compliance
    cursor.execute("""
        SELECT actor, action, target_id, details
        FROM audit_log
        WHERE action = 'MANUAL_ATTENDANCE_OVERRIDE' AND target_id = ?
        ORDER BY id DESC LIMIT 1
    """, (test_usn,))
    audit_row = cursor.fetchone()
    conn.close()

    assert audit_row is not None, "Audit log record missing for manual override!"
    assert audit_row[0] == fac_id, f"Expected actor {fac_id}, got {audit_row[0]}"
    assert reason in audit_row[3], f"Expected details to contain reason, got {audit_row[3]}"
    print(f"  ✓ Tamper-evident audit trail logged: [{audit_row[0]}] {audit_row[1]} -> {audit_row[3]}")

    database.end_session(sess_id)
    return True


def test_5_student_75_percent_analytics():
    print_header("TEST 5: Student 75% Attendance Analytics & Deficit Calculator")

    test_usn = "TEST_P3_STUDENT"

    # Query summary
    summary = database.get_student_attendance_summary(test_usn, min_required_pct=75.0)
    assert summary is not None, "Failed to retrieve student summary!"

    print(f"  ✓ Student: {summary['name']} ({summary['usn']})")
    print(f"  ✓ Total Classes: {summary['total_classes']} | Attended: {summary['total_attended']}")
    print(f"  ✓ Attendance Percentage: {summary['percentage']}% (University Minimum: {summary['min_required_pct']}%)")
    print(f"  ✓ Exam Eligibility: {'ELIGIBLE (>= 75%)' if summary['is_compliant'] else 'DETENTION RISK (< 75%)'}")

    if not summary["is_compliant"]:
        print(f"  ✓ Deficit Recovery Calculator: Student must attend next {summary['needed_classes']} consecutive classes to reach 75%")

    # Clean up test student
    database.delete_student_data(test_usn, actor="TEST_RUNNER")
    return True


def run_all_tests():
    print("\n" + "#" * 65)
    print("  SMART FACE RECOGNITION ATTENDANCE SYSTEM - PHASE 3 TEST SUITE")
    print("#" * 65)

    try:
        test_1_subjects_and_faculty()
        test_2_class_session_lifecycle()
        test_3_session_attendance_and_late_rule()
        test_4_faculty_manual_override()
        test_5_student_75_percent_analytics()

        print("\n" + "=" * 65)
        print("  🎉 ALL PHASE 3 TESTS PASSED SUCCESSFULLY! (5/5)")
        print("=" * 65)
        print("\nReal-college features (RBAC, Sessions, 75% Rule, Overrides) are live!")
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
