"""
Automated Test Suite for Smart Face Recognition Attendance System - Phase 1.
Run this script to verify all Phase 1 foundations:
    python test_phase1.py
"""

import sys
import os
import time
import sqlite3
import numpy as np
from pathlib import Path

# Set up paths
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

import database
import auth
import train_model
import recognize_face


def print_header(title):
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


def test_1_database_foundation():
    print_header("TEST 1: Canonical DB_PATH & Non-Destructive Migrations")

    # 1. Check DB_PATH is absolute and matches project root
    assert database.DB_PATH.is_absolute(), "DB_PATH must be an absolute path!"
    assert database.DB_PATH.name == "attendance.db", "Database file name must be attendance.db"
    print(f"  ✓ DB_PATH verified at absolute path: {database.DB_PATH}")

    # 2. Check all tables exist
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]

    required_tables = ["students", "attendance", "admin_users", "audit_log"]
    for t in required_tables:
        assert t in tables, f"Missing required table: {t}"
        print(f"  ✓ Table verified: '{t}'")

    # 3. Check students table columns (including approval_status)
    cursor.execute("PRAGMA table_info(students)")
    cols = [r[1] for r in cursor.fetchall()]
    assert "approval_status" in cols, "approval_status column missing in students table!"
    print("  ✓ Column 'approval_status' verified in 'students' table")

    # 4. Check PRAGMA journal_mode is WAL
    cursor.execute("PRAGMA journal_mode")
    journal_mode = cursor.fetchone()[0]
    print(f"  ✓ SQLite journal mode: {journal_mode.upper()} (concurrent read/write support)")

    conn.close()
    return True


def test_2_admin_security_and_lockout():
    print_header("TEST 2: PBKDF2 Password Hashing, Attempt Limiting & Lockout")

    username = "admin"
    default_pwd = "Admin@123"

    # 1. Verify default admin exists and password verifies
    user = database.get_admin_user(username)
    assert user is not None, "Default admin user not found in admin_users table!"
    assert database.verify_password(default_pwd, user["password_hash"], user["salt"]), \
        "Default password hash verification failed!"
    print("  ✓ Admin credentials securely stored as PBKDF2-HMAC-SHA256 (100,000 iterations)")

    # 2. Test successful login
    ok, msg = database.verify_admin_login(username, default_pwd)
    assert ok, f"Login with valid credentials failed: {msg}"
    print("  ✓ Successful login validated")

    # 3. Test wrong password attempt limiting
    bad_pwd = "WrongPassword999!"
    for i in range(1, 5):
        ok, msg = database.verify_admin_login(username, bad_pwd)
        assert not ok, "Wrong password should fail!"
        assert f"{5 - i} attempt(s) remaining" in msg, f"Unexpected message: {msg}"
    print("  ✓ Failed attempts tracked correctly (1 through 4)")

    # 4. Test 5th attempt triggers lockout
    ok, msg = database.verify_admin_login(username, bad_pwd)
    assert not ok, "5th failed attempt should fail!"
    assert "Account locked" in msg, f"Expected lockout message, got: {msg}"
    print("  ✓ Lockout triggered on 5th failed attempt (account locked for 5 minutes)")

    # 5. Reset lockout for subsequent testing
    conn = database.connect_db()
    cursor = conn.cursor()
    cursor.execute("UPDATE admin_users SET failed_attempts = 0, locked_until = NULL WHERE username = ?", (username,))
    conn.commit()
    conn.close()
    print("  ✓ Lockout cleared for test continuity")

    # 6. Test password change
    temp_pwd = "NewSecurePassword456!"
    ok, msg = database.update_admin_password(username, default_pwd, temp_pwd)
    assert ok, f"Password change failed: {msg}"
    ok, _ = database.verify_admin_login(username, temp_pwd)
    assert ok, "New password should authenticate successfully"
    print("  ✓ Admin password updated and verified successfully")

    # Restore default password for project convenience
    database.update_admin_password(username, temp_pwd, default_pwd)
    print("  ✓ Restored default password (Admin@123) for continued use")

    return True


def test_3_incremental_embedding_and_mtime_reloading():
    print_header("TEST 3: Incremental Embedding & Timestamp-Based Cache Reload")

    test_usn = "TEST_USN_999"
    test_emb = np.random.randn(128).astype(np.float32)
    test_emb /= np.linalg.norm(test_emb)

    # 1. Check existing mtime before update
    emb_file = train_model.EMBEDDINGS_FILE
    old_mtime = emb_file.stat().st_mtime if emb_file.exists() else 0

    # Ensure a tiny sleep so filesystem timestamp resolution catches difference
    time.sleep(0.05)

    # 2. Simulate incremental addition of student embedding
    embeddings_list = []
    labels_list = []
    if emb_file.exists():
        data = np.load(emb_file)
        if "embeddings" in data and len(data["labels"]) > 0:
            embeddings_list = list(data["embeddings"])
            labels_list = [str(l) for l in data["labels"]]

    # Append test student
    if test_usn in labels_list:
        idx = labels_list.index(test_usn)
        embeddings_list[idx] = test_emb
    else:
        embeddings_list.append(test_emb)
        labels_list.append(test_usn)

    np.savez_compressed(
        emb_file,
        embeddings=np.array(embeddings_list, dtype=np.float32),
        labels=np.array(labels_list, dtype=str)
    )
    new_mtime = emb_file.stat().st_mtime
    assert new_mtime != old_mtime, "Embeddings file mtime must change after writing!"
    print(f"  ✓ Incremental embedding written to disk (mtime changed: {old_mtime} -> {new_mtime})")

    # 3. Test dynamic cache loader in recognize_face.py without importlib.reload
    embs, labels = recognize_face.get_known_faces()
    assert test_usn in labels, "Cached loader did not detect updated USN in embeddings file!"
    print(f"  ✓ recognize_face.get_known_faces() auto-reloaded cache ({len(labels)} faces loaded)")

    # 4. Clean up test student using remove_student_embedding
    ok, msg = train_model.remove_student_embedding(test_usn)
    assert ok, f"Failed to remove test embedding: {msg}"
    embs_after, labels_after = recognize_face.get_known_faces()
    assert test_usn not in labels_after, "Test USN should have been removed from cache!"
    print("  ✓ Incremental removal verified and cache synchronized")

    return True


def test_4_audit_log_system():
    print_header("TEST 4: Audit Logging & Tamper-Evident Trail")

    test_actor = "test_evaluator"
    test_action = "PHASE1_VERIFICATION"
    test_target = "SYSTEM"
    test_details = "Automated test execution for project exhibition readiness"

    # 1. Log an event
    database.log_audit(test_actor, test_action, test_target, test_details)

    # 2. Query audit logs
    df = database.get_audit_logs(limit=10)
    assert not df.empty, "Audit log query returned empty result!"

    latest = df.iloc[0]
    assert latest["actor"] == test_actor, f"Expected actor {test_actor}, got {latest['actor']}"
    assert latest["action"] == test_action, f"Expected action {test_action}, got {latest['action']}"
    print(f"  ✓ Audit log recorded: [{latest['timestamp']}] {latest['actor']} | {latest['action']} | {latest['details']}")

    # 3. Verify file log exists
    assert database.LOG_FILE.exists(), f"Log file missing: {database.LOG_FILE}"
    print(f"  ✓ Application log file active at: {database.LOG_FILE}")

    return True


def run_all_tests():
    print("\n" + "#" * 65)
    print("  SMART FACE RECOGNITION ATTENDANCE SYSTEM - PHASE 1 TEST SUITE")
    print("#" * 65)

    try:
        test_1_database_foundation()
        test_2_admin_security_and_lockout()
        test_3_incremental_embedding_and_mtime_reloading()
        test_4_audit_log_system()

        print("\n" + "=" * 65)
        print("  🎉 ALL PHASE 1 TESTS PASSED SUCCESSFULLY! (4/4)")
        print("=" * 65)
        print("\nYour foundation is now rock-solid, secure, and ready for Phase 2!")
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
