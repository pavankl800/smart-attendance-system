"""
Database Management Module for Smart Face Recognition Attendance System.
Phase 4: Adds system settings (SMTP), student email column, comprehensive analytics
queries, at-risk (<75%) student filters, and predictive trend analysis.
"""

import sqlite3
import hashlib
import secrets
import hmac
import logging
import shutil
from pathlib import Path
from datetime import datetime, timedelta

# ==========================================
# 1. CENTRAL PATH CONFIGURATION
# ==========================================
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "attendance.db"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 2. LOGGING CONFIGURATION
# ==========================================
LOG_FILE = LOG_DIR / "attendance_system.log"

logger = logging.getLogger("SmartAttendance")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
    )

    # File Handler
    file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)


# ==========================================
# 3. DATABASE CONNECTION
# ==========================================
def connect_db(timeout=10.0):
    """
    Connect to SQLite database at the single canonical DB_PATH.
    Enables WAL mode for concurrency between Streamlit and background threads.
    """
    conn = sqlite3.connect(DB_PATH, timeout=timeout)
    try:
        conn.execute("PRAGMA journal_mode=WAL")
    except sqlite3.Error:
        pass
    return conn


# ==========================================
# 4. PASSWORD HASHING (PBKDF2-HMAC-SHA256)
# ==========================================
def hash_password(password: str, salt: str = None) -> tuple[str, str]:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with 100,000 iterations."""
    if salt is None:
        salt = secrets.token_hex(16)
    key = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        100000
    )
    return key.hex(), salt


def verify_password(password: str, password_hash: str, salt: str) -> bool:
    """Verify password against stored PBKDF2 hash using constant-time comparison."""
    try:
        calculated_hash, _ = hash_password(password, salt)
        return hmac.compare_digest(calculated_hash, password_hash)
    except Exception as e:
        logger.error(f"Password verification error: {e}")
        return False


# ==========================================
# 5. AUDIT LOGGING
# ==========================================
def log_audit(actor: str, action: str, target_id: str = "", details: str = ""):
    """Record a security or administrative action in audit_log table and system log."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        conn = connect_db()
        cursor = conn.cursor()
        cursor.execute("""
            INSERT INTO audit_log (timestamp, actor, action, target_id, details)
            VALUES (?, ?, ?, ?, ?)
        """, (timestamp, actor, action, target_id, details))
        conn.commit()
        conn.close()
        logger.info(f"[AUDIT] {actor} | {action} | target: {target_id} | {details}")
    except Exception as e:
        logger.error(f"Failed to record audit log: {e}")


def get_audit_logs(limit: int = 100):
    """Retrieve the most recent audit records."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("""
            SELECT id, timestamp, actor, action, target_id, details
            FROM audit_log
            ORDER BY id DESC
            LIMIT ?
        """, conn, params=(limit,))
    finally:
        conn.close()


# ==========================================
# 6. TABLE INITIALIZATION & SAFE MIGRATIONS
# ==========================================
def create_table():
    """Initialize all database tables and perform non-destructive migrations."""
    conn = connect_db()
    cursor = conn.cursor()

    # 1. Students Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS students (
            usn TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            year TEXT NOT NULL,
            face_image_path TEXT,
            approval_status TEXT DEFAULT 'Approved',
            quality_score REAL DEFAULT 0.0,
            is_encrypted INTEGER DEFAULT 0,
            email TEXT DEFAULT NULL
        )
    """)

    cursor.execute("PRAGMA table_info(students)")
    student_cols = [col[1] for col in cursor.fetchall()]

    if "approval_status" not in student_cols:
        cursor.execute("ALTER TABLE students ADD COLUMN approval_status TEXT DEFAULT 'Approved'")
    if "quality_score" not in student_cols:
        cursor.execute("ALTER TABLE students ADD COLUMN quality_score REAL DEFAULT 0.0")
    if "is_encrypted" not in student_cols:
        cursor.execute("ALTER TABLE students ADD COLUMN is_encrypted INTEGER DEFAULT 0")
    if "email" not in student_cols:
        cursor.execute("ALTER TABLE students ADD COLUMN email TEXT DEFAULT NULL")
        logger.info("Migrated 'students' table: added 'email' column for notifications.")

    # 2. Subjects Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS subjects (
            code TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            semester TEXT NOT NULL
        )
    """)

    # 3. Faculty Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS faculty (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            faculty_id TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            email TEXT,
            department TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)

    # 4. Class Sessions Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_code TEXT UNIQUE NOT NULL,
            subject_code TEXT NOT NULL,
            faculty_id TEXT NOT NULL,
            department TEXT NOT NULL,
            semester TEXT NOT NULL,
            date TEXT NOT NULL,
            start_time TEXT NOT NULL,
            end_time TEXT,
            status TEXT DEFAULT 'ACTIVE',
            late_threshold_minutes INTEGER DEFAULT 10,
            FOREIGN KEY (subject_code) REFERENCES subjects(code),
            FOREIGN KEY (faculty_id) REFERENCES faculty(faculty_id)
        )
    """)

    # 5. Attendance Table
    
    # 5. Attendance Table - SAFE INITIALIZATION & MIGRATION

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            usn TEXT NOT NULL,
            session_id INTEGER DEFAULT NULL,
            subject_code TEXT DEFAULT 'GENERAL',
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT DEFAULT 'Present',
            marked_by TEXT DEFAULT 'FACE_AI',
            remarks TEXT DEFAULT NULL,
            FOREIGN KEY (usn) REFERENCES students(usn),
            FOREIGN KEY (session_id) REFERENCES sessions(id)
        )
    """)

    # Check existing attendance columns
    cursor.execute("PRAGMA table_info(attendance)")
    att_cols = [col[1] for col in cursor.fetchall()]

    # Add missing columns safely
    if "session_id" not in att_cols:
        cursor.execute(
            "ALTER TABLE attendance ADD COLUMN session_id INTEGER DEFAULT NULL"
        )

    if "subject_code" not in att_cols:
        cursor.execute(
            "ALTER TABLE attendance ADD COLUMN subject_code TEXT DEFAULT 'GENERAL'"
        )

    if "marked_by" not in att_cols:
        cursor.execute(
            "ALTER TABLE attendance ADD COLUMN marked_by TEXT DEFAULT 'FACE_AI'"
        )

    if "remarks" not in att_cols:
        cursor.execute(
            "ALTER TABLE attendance ADD COLUMN remarks TEXT DEFAULT NULL"
        )

    # Create indexes
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_att_usn_session
        ON attendance(usn, session_id)
    """)

    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_att_usn_date
        ON attendance(usn, date)
    """)


    # 6. Admin Users Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS admin_users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            failed_attempts INTEGER DEFAULT 0,
            locked_until TEXT DEFAULT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    # 7. Audit Log Table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS audit_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            actor TEXT NOT NULL,
            action TEXT NOT NULL,
            target_id TEXT,
            details TEXT
        )
    """)

    # 8. System Settings Table (Phase 4: SMTP & Thresholds)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS system_settings (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at TEXT NOT NULL
        )
    """)

    conn.commit()

    # Seed default admin user
    cursor.execute("SELECT COUNT(*) FROM admin_users")
    if cursor.fetchone()[0] == 0:
        default_pwd_hash, salt = hash_password("Admin@123")
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute("""
            INSERT INTO admin_users (
                username, password_hash, salt, failed_attempts,
                locked_until, created_at, updated_at
            ) VALUES ('admin', ?, ?, 0, NULL, ?, ?)
        """, (default_pwd_hash, salt, now_str, now_str))
        conn.commit()

    # Seed default subjects
    cursor.execute("SELECT COUNT(*) FROM subjects")
    if cursor.fetchone()[0] == 0:
        default_subjects = [
            ("21CS51", "Database Management Systems", "CSE", "5th Sem"),
            ("21CS52", "Computer Networks", "CSE", "5th Sem"),
            ("21CS53", "Theory of Computation", "CSE", "5th Sem"),
            ("21CS54", "Artificial Intelligence & ML", "CSE", "5th Sem"),
            ("21IS51", "Software Engineering", "ISE", "5th Sem"),
            ("21EC51", "Digital Signal Processing", "ECE", "5th Sem")
        ]
        cursor.executemany("INSERT INTO subjects (code, name, department, semester) VALUES (?, ?, ?, ?)", default_subjects)
        conn.commit()

    # Seed default faculty
    cursor.execute("SELECT COUNT(*) FROM faculty")
    if cursor.fetchone()[0] == 0:
        fac_pwd_hash, fac_salt = hash_password("Faculty@123")
        default_faculty = [
            ("FAC001", "Prof. Rajesh Sharma", "sharma@college.edu", "CSE", fac_pwd_hash, fac_salt),
            ("FAC002", "Dr. Ananya Rao", "ananya@college.edu", "ISE", fac_pwd_hash, fac_salt),
            ("FAC003", "Prof. Vikram Patil", "patil@college.edu", "ECE", fac_pwd_hash, fac_salt)
        ]
        cursor.executemany("INSERT INTO faculty (faculty_id, name, email, department, password_hash, salt) VALUES (?, ?, ?, ?, ?, ?)", default_faculty)
        conn.commit()

    # Seed default SMTP settings
    default_settings = [
        ("smtp_host", "smtp.gmail.com"),
        ("smtp_port", "587"),
        ("smtp_sender", "attendance-alerts@college.edu"),
        ("smtp_password", ""),
        ("min_attendance_threshold", "75.0")
    ]
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for k, v in default_settings:
        cursor.execute("INSERT OR IGNORE INTO system_settings (key, value, updated_at) VALUES (?, ?, ?)", (k, v, now_str))
    conn.commit()

    conn.close()


# ==========================================
# 7. SYSTEM SETTINGS HELPERS (SMTP & CONFIG)
# ==========================================
def get_system_setting(key: str, default: str = "") -> str:
    """Retrieve system configuration value."""
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT value FROM system_settings WHERE key = ?", (key,))
    row = cursor.fetchone()
    conn.close()
    return row[0] if row else default


def set_system_setting(key: str, value: str) -> bool:
    """Store or update system configuration value."""
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO system_settings (key, value, updated_at)
            VALUES (?, ?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = excluded.updated_at
        """, (key, str(value), now_str))
        conn.commit()
        return True
    except Exception as e:
        logger.error(f"Error setting config {key}: {e}")
        return False
    finally:
        conn.close()


# ==========================================
# 8. ADMIN & FACULTY AUTH HELPERS
# ==========================================
def get_admin_user(username: str):
    """Fetch admin user record by username."""
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT username, password_hash, salt, failed_attempts, locked_until FROM admin_users WHERE username = ?", (username,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"username": row[0], "password_hash": row[1], "salt": row[2], "failed_attempts": row[3], "locked_until": row[4]}
    return None


def verify_admin_login(username: str, password: str, max_attempts: int = 5, lockout_minutes: int = 5) -> tuple[bool, str]:
    """Authenticate admin credentials with lockout enforcement."""
    user = get_admin_user(username)
    now = datetime.now()
    if not user:
        log_audit(username or "unknown", "ADMIN_LOGIN_FAILED", username, "User not found")
        return False, "Invalid username or password."

    if user["locked_until"]:
        try:
            lockout_time = datetime.strptime(user["locked_until"], "%Y-%m-%d %H:%M:%S")
            if now < lockout_time:
                rem = int((lockout_time - now).total_seconds())
                log_audit(username, "ADMIN_LOGIN_BLOCKED", username, f"Account locked ({rem}s remaining)")
                return False, f"Account locked due to repeated failed attempts. Retry in {rem} seconds."
        except ValueError:
            pass

    is_valid = verify_password(password, user["password_hash"], user["salt"])
    conn = connect_db()
    cursor = conn.cursor()
    if is_valid:
        cursor.execute("UPDATE admin_users SET failed_attempts = 0, locked_until = NULL, updated_at = ? WHERE username = ?", (now.strftime("%Y-%m-%d %H:%M:%S"), username))
        conn.commit()
        conn.close()
        log_audit(username, "ADMIN_LOGIN_SUCCESS", username, "Successful admin login")
        return True, "Login successful!"
    else:
        new_attempts = user["failed_attempts"] + 1
        if new_attempts >= max_attempts:
            locked_str = (now + timedelta(minutes=lockout_minutes)).strftime("%Y-%m-%d %H:%M:%S")
            cursor.execute("UPDATE admin_users SET failed_attempts = ?, locked_until = ?, updated_at = ? WHERE username = ?", (new_attempts, locked_str, now.strftime("%Y-%m-%d %H:%M:%S"), username))
            conn.commit()
            conn.close()
            log_audit(username, "ADMIN_LOCKOUT", username, f"Account locked for {lockout_minutes} min")
            return False, f"Account locked for {lockout_minutes} minutes due to repeated failed attempts."
        else:
            cursor.execute("UPDATE admin_users SET failed_attempts = ?, updated_at = ? WHERE username = ?", (new_attempts, now.strftime("%Y-%m-%d %H:%M:%S"), username))
            conn.commit()
            conn.close()
            rem = max_attempts - new_attempts
            log_audit(username, "ADMIN_LOGIN_FAILED", username, f"Failed attempt {new_attempts}/{max_attempts}")
            return False, f"Invalid username or password. {rem} attempt(s) remaining."


def update_admin_password(username: str, current_password: str, new_password: str) -> tuple[bool, str]:
    """Change admin password after verifying current password."""
    if len(new_password) < 8:
        return False, "New password must be at least 8 characters long."
    user = get_admin_user(username)
    if not user:
        return False, "Admin user not found."
    if not verify_password(current_password, user["password_hash"], user["salt"]):
        log_audit(username, "PASSWORD_CHANGE_FAILED", username, "Current password incorrect")
        return False, "Current password is incorrect."

    new_hash, new_salt = hash_password(new_password)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("UPDATE admin_users SET password_hash = ?, salt = ?, updated_at = ? WHERE username = ?", (new_hash, new_salt, now_str, username))
    conn.commit()
    conn.close()
    log_audit(username, "PASSWORD_CHANGED", username, "Admin password updated successfully")
    return True, "Password updated successfully!"


def add_faculty(faculty_id: str, name: str, email: str, department: str, password: str = "Faculty@123") -> bool:
    """Register a new faculty member."""
    pwd_hash, salt = hash_password(password)
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO faculty (faculty_id, name, email, department, password_hash, salt) VALUES (?, ?, ?, ?, ?, ?)", (faculty_id.strip().upper(), name.strip(), email.strip(), department, pwd_hash, salt))
        conn.commit()
        log_audit("ADMIN", "FACULTY_ADDED", faculty_id, f"Added faculty {name} ({department})")
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_faculty_by_id(faculty_id: str):
    """Fetch faculty member by ID."""
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT faculty_id, name, email, department, password_hash, salt FROM faculty WHERE faculty_id = ?", (faculty_id.strip().upper(),))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {"faculty_id": row[0], "name": row[1], "email": row[2], "department": row[3], "password_hash": row[4], "salt": row[5]}
    return None


def verify_faculty_login(faculty_id: str, password: str) -> tuple[bool, dict, str]:
    """Authenticate faculty credentials."""
    fac = get_faculty_by_id(faculty_id)
    if not fac:
        log_audit(faculty_id or "unknown", "FACULTY_LOGIN_FAILED", faculty_id, "Faculty ID not found")
        return False, {}, "Invalid Faculty ID or password."
    if verify_password(password, fac["password_hash"], fac["salt"]):
        log_audit(fac["name"], "FACULTY_LOGIN_SUCCESS", faculty_id, "Faculty logged in successfully")
        return True, fac, "Login successful!"
    else:
        log_audit(fac["name"], "FACULTY_LOGIN_FAILED", faculty_id, "Incorrect password")
        return False, {}, "Invalid Faculty ID or password."


def get_all_faculty():
    """Retrieve all faculty as DataFrame."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("SELECT faculty_id, name, email, department FROM faculty ORDER BY name", conn)
    finally:
        conn.close()


# ==========================================
# 9. SUBJECT MANAGEMENT
# ==========================================
def add_subject(code: str, name: str, department: str, semester: str) -> bool:
    """Register a new subject."""
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("INSERT INTO subjects (code, name, department, semester) VALUES (?, ?, ?, ?)", (code.strip().upper(), name.strip(), department, semester))
        conn.commit()
        log_audit("ADMIN", "SUBJECT_ADDED", code, f"Added subject: {name} ({semester})")
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def get_subjects(department: str = None):
    """Retrieve subjects list as DataFrame."""
    import pandas as pd
    conn = connect_db()
    try:
        if department:
            return pd.read_sql_query("SELECT code, name, department, semester FROM subjects WHERE department = ? ORDER BY code", conn, params=(department,))
        return pd.read_sql_query("SELECT code, name, department, semester FROM subjects ORDER BY code", conn)
    finally:
        conn.close()


# ==========================================
# 10. CLASS SESSIONS
# ==========================================
def start_session(subject_code: str, faculty_id: str, department: str, semester: str, late_threshold_minutes: int = 10) -> tuple[bool, dict, str]:
    """Start an active attendance session for a class period."""
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")
    session_code = f"SESS-{now.strftime('%Y%m%d%H%M%S')}-{subject_code}"

    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT id, session_code, subject_code FROM sessions WHERE faculty_id = ? AND status = 'ACTIVE'", (faculty_id,))
    active = cursor.fetchone()
    if active:
        conn.close()
        return False, {}, f"You already have an active session for subject {active[2]} (Code: {active[1]}). Please end it first."

    try:
        cursor.execute("""
            INSERT INTO sessions
            (session_code, subject_code, faculty_id, department, semester, date, start_time, status, late_threshold_minutes)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)
        """, (session_code, subject_code, faculty_id, department, semester, date_str, time_str, late_threshold_minutes))
        session_id = cursor.lastrowid
        conn.commit()

        session_dict = {
            "id": session_id, "session_code": session_code, "subject_code": subject_code,
            "faculty_id": faculty_id, "department": department, "semester": semester,
            "date": date_str, "start_time": time_str, "late_threshold_minutes": late_threshold_minutes
        }
        log_audit(faculty_id, "SESSION_STARTED", session_code, f"Subject: {subject_code}, Late threshold: {late_threshold_minutes} min")
        return True, session_dict, "Class attendance session started successfully!"
    except Exception as e:
        conn.rollback()
        return False, {}, str(e)
    finally:
        conn.close()


def end_session(session_id: int) -> bool:
    """End an active attendance session."""
    now = datetime.now()
    end_time_str = now.strftime("%H:%M:%S")
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("UPDATE sessions SET status = 'COMPLETED', end_time = ? WHERE id = ?", (end_time_str, session_id))
        conn.commit()
        log_audit("FACULTY", "SESSION_ENDED", str(session_id), f"Session ended at {end_time_str}")
        return True
    except Exception as e:
        logger.error(f"Error ending session {session_id}: {e}")
        return False
    finally:
        conn.close()


def get_active_session(faculty_id: str = None):
    """Retrieve the currently active attendance session."""
    conn = connect_db()
    cursor = conn.cursor()
    if faculty_id:
        cursor.execute("""
            SELECT s.id, s.session_code, s.subject_code, sub.name, s.faculty_id, f.name,
                   s.department, s.semester, s.date, s.start_time, s.late_threshold_minutes
            FROM sessions s
            JOIN subjects sub ON s.subject_code = sub.code
            JOIN faculty f ON s.faculty_id = f.faculty_id
            WHERE s.faculty_id = ? AND s.status = 'ACTIVE'
            ORDER BY s.id DESC LIMIT 1
        """, (faculty_id,))
    else:
        cursor.execute("""
            SELECT s.id, s.session_code, s.subject_code, sub.name, s.faculty_id, f.name,
                   s.department, s.semester, s.date, s.start_time, s.late_threshold_minutes
            FROM sessions s
            JOIN subjects sub ON s.subject_code = sub.code
            JOIN faculty f ON s.faculty_id = f.faculty_id
            WHERE s.status = 'ACTIVE'
            ORDER BY s.id DESC LIMIT 1
        """)
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "id": row[0], "session_code": row[1], "subject_code": row[2], "subject_name": row[3],
            "faculty_id": row[4], "faculty_name": row[5], "department": row[6], "semester": row[7],
            "date": row[8], "start_time": row[9], "late_threshold_minutes": row[10]
        }
    return None


def get_all_sessions(limit: int = 50):
    """Retrieve session history."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("""
            SELECT s.id, s.session_code, s.subject_code, sub.name as subject_name,
                   f.name as faculty_name, s.date, s.start_time, s.end_time, s.status
            FROM sessions s
            LEFT JOIN subjects sub ON s.subject_code = sub.code
            LEFT JOIN faculty f ON s.faculty_id = f.faculty_id
            ORDER BY s.id DESC LIMIT ?
        """, conn, params=(limit,))
    finally:
        conn.close()


# ==========================================
# 11. ATTENDANCE & OVERRIDES
# ==========================================
def mark_attendance(usn: str) -> bool:
    """Intelligent attendance marking handler."""
    active_sess = get_active_session()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    if active_sess:
        session_id = active_sess["id"]
        subject_code = active_sess["subject_code"]
        status = "Present"
        try:
            session_start = datetime.strptime(f"{active_sess['date']} {active_sess['start_time']}", "%Y-%m-%d %H:%M:%S")
            minutes_elapsed = (now - session_start).total_seconds() / 60.0
            if minutes_elapsed > active_sess["late_threshold_minutes"]:
                status = "Late"
        except Exception:
            status = "Present"

        return mark_session_attendance(usn=usn, session_id=session_id, subject_code=subject_code, status=status, marked_by="FACE_AI")
    else:
        conn = connect_db()
        cursor = conn.cursor()
        try:
            cursor.execute("SELECT id FROM attendance WHERE usn = ? AND date = ? AND session_id IS NULL", (usn, date_str))
            if cursor.fetchone():
                return False
            cursor.execute("""
                INSERT INTO attendance (usn, session_id, subject_code, date, time, status, marked_by)
                VALUES (?, NULL, 'GENERAL', ?, ?, 'Present', 'FACE_AI')
            """, (usn, date_str, time_str))
            conn.commit()
            log_audit("SYSTEM", "ATTENDANCE_MARKED", usn, f"General Attendance Date: {date_str}, Time: {time_str}")
            return True
        except Exception as e:
            logger.error(f"Error marking general attendance: {e}")
            return False
        finally:
            conn.close()


def mark_session_attendance(usn: str, session_id: int, subject_code: str, status: str = "Present", marked_by: str = "FACE_AI", remarks: str = None) -> bool:
    """Record attendance for a specific class session."""
    conn = connect_db()
    cursor = conn.cursor()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    try:
        cursor.execute("SELECT id FROM attendance WHERE usn = ? AND session_id = ?", (usn, session_id))
        if cursor.fetchone():
            return False
        cursor.execute("""
            INSERT INTO attendance (usn, session_id, subject_code, date, time, status, marked_by, remarks)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, (usn, session_id, subject_code, date_str, time_str, status, marked_by, remarks))
        conn.commit()
        log_audit(marked_by, "SESSION_ATTENDANCE", usn, f"Session #{session_id} ({subject_code}) marked {status}")
        return True
    except Exception as e:
        logger.error(f"Error recording session attendance for {usn}: {e}")
        return False
    finally:
        conn.close()


def manual_attendance_override(usn: str, session_id: int, status: str, faculty_id: str, reason: str) -> tuple[bool, str]:
    """Faculty manual override with mandatory reason logging."""
    if not reason.strip():
        return False, "A mandatory override reason must be provided."

    conn = connect_db()
    cursor = conn.cursor()
    now = datetime.now()
    date_str = now.strftime("%Y-%m-%d")
    time_str = now.strftime("%H:%M:%S")

    cursor.execute("SELECT subject_code FROM sessions WHERE id = ?", (session_id,))
    s_row = cursor.fetchone()
    if not s_row:
        conn.close()
        return False, "Invalid session ID."
    subject_code = s_row[0]

    try:
        cursor.execute("SELECT id FROM attendance WHERE usn = ? AND session_id = ?", (usn, session_id))
        existing = cursor.fetchone()
        if existing:
            cursor.execute("""
                UPDATE attendance
                SET status = ?, marked_by = ?, remarks = ?, time = ?
                WHERE id = ?
            """, (status, f"FACULTY:{faculty_id}", f"MANUAL OVERRIDE: {reason}", time_str, existing[0]))
        else:
            cursor.execute("""
                INSERT INTO attendance (usn, session_id, subject_code, date, time, status, marked_by, remarks)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (usn, session_id, subject_code, date_str, time_str, status, f"FACULTY:{faculty_id}", f"MANUAL OVERRIDE: {reason}"))
        conn.commit()
        log_audit(faculty_id, "MANUAL_ATTENDANCE_OVERRIDE", usn, f"Override for Session #{session_id} ({subject_code}) to '{status}'. Reason: {reason}")
        return True, f"Attendance status for {usn} manually set to '{status}'."
    except Exception as e:
        conn.rollback()
        return False, str(e)
    finally:
        conn.close()


def get_session_attendance_list(session_id: int):
    """Retrieve all attendance entries for a specific class session."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("""
            SELECT a.usn, s.name, s.department, a.time, a.status, a.marked_by, a.remarks
            FROM attendance a
            JOIN students s ON a.usn = s.usn
            WHERE a.session_id = ?
            ORDER BY a.time DESC
        """, conn, params=(session_id,))
    finally:
        conn.close()


# ==========================================
# 12. STUDENT SUMMARY & PREDICTIVE ANALYTICS
# ==========================================
def get_student_attendance_summary(usn: str, min_required_pct: float = 75.0) -> dict:
    """Calculate comprehensive student attendance analytics."""
    conn = connect_db()
    cursor = conn.cursor()
    student = get_student_by_usn(usn)
    if not student:
        conn.close()
        return None

    cursor.execute("SELECT COUNT(DISTINCT id) FROM sessions WHERE department = ? AND status = 'COMPLETED'", (student["department"],))
    total_conducted = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM attendance WHERE usn = ? AND status IN ('Present', 'Late')", (usn,))
    total_attended = cursor.fetchone()[0]

    total_classes = max(total_conducted, total_attended)
    pct = 100.0 if total_classes == 0 else round((total_attended / total_classes) * 100.0, 1)
    is_compliant = pct >= min_required_pct

    needed_classes = 0
    if not is_compliant and total_classes > 0:
        needed = (0.75 * total_classes - total_attended) / 0.25
        needed_classes = max(0, int(needed + 0.999))

    import pandas as pd
    subject_df = pd.read_sql_query("""
        SELECT
            COALESCE(sub.name, a.subject_code) as subject_name,
            a.subject_code,
            COUNT(*) as attended_classes,
            SUM(CASE WHEN a.status = 'Late' THEN 1 ELSE 0 END) as late_classes
        FROM attendance a
        LEFT JOIN subjects sub ON a.subject_code = sub.code
        WHERE a.usn = ? AND a.status IN ('Present', 'Late')
        GROUP BY a.subject_code
    """, conn, params=(usn,))
    conn.close()

    return {
        "usn": usn, "name": student["name"], "department": student["department"],
        "year": student["year"], "email": student.get("email"),
        "total_classes": total_classes, "total_attended": total_attended,
        "percentage": pct, "min_required_pct": min_required_pct,
        "is_compliant": is_compliant, "needed_classes": needed_classes,
        "subject_breakdown": subject_df
    }


def get_student_predictive_trend(usn: str) -> dict:
    """
    Predictive drop analysis:
    Computes rolling attendance trajectory comparing earlier vs. recent class periods.
    Flags students whose attendance is actively declining before exam detention.
    """
    import pandas as pd
    conn = connect_db()
    try:
        df = pd.read_sql_query("""
            SELECT date, time, status
            FROM attendance
            WHERE usn = ?
            ORDER BY date ASC, time ASC
        """, conn, params=(usn,))
    finally:
        conn.close()

    if df.empty or len(df) < 4:
        return {
            "trend": "Insufficient Data",
            "delta_pct": 0.0,
            "status_label": "⚪ Insufficient Data",
            "is_dropping": False
        }

    # Split into first half and recent half
    mid = len(df) // 2
    first_half = df.iloc[:mid]
    recent_half = df.iloc[mid:]

    first_rate = (len(first_half[first_half["status"].isin(["Present", "Late"])]) / len(first_half)) * 100.0
    recent_rate = (len(recent_half[recent_half["status"].isin(["Present", "Late"])]) / len(recent_half)) * 100.0
    delta = round(recent_rate - first_rate, 1)

    if delta <= -12.0:
        trend = "Steeply Declining"
        label = f"🔴 Declining ({delta}%)"
        is_dropping = True
    elif delta < 0:
        trend = "Slight Drop"
        label = f"🟡 Slight Drop ({delta}%)"
        is_dropping = True
    elif delta >= 10.0:
        trend = "Improving"
        label = f"🟢 Improving (+{delta}%)"
        is_dropping = False
    else:
        trend = "Stable"
        label = f"🟢 Stable ({delta}%)"
        is_dropping = False

    return {
        "trend": trend,
        "delta_pct": delta,
        "first_rate": round(first_rate, 1),
        "recent_rate": round(recent_rate, 1),
        "status_label": label,
        "is_dropping": is_dropping
    }


def get_at_risk_students(min_pct: float = 75.0):
    """
    Retrieve all approved students whose attendance is below the minimum threshold (< 75%),
    annotated with their deficit recovery needed and predictive trend flags.
    """
    import pandas as pd
    students_df = get_students()
    if students_df.empty:
        return pd.DataFrame()

    approved = students_df[students_df["approval_status"] == "Approved"]
    at_risk_list = []

    for _, s in approved.iterrows():
        usn = s["usn"]
        summary = get_student_attendance_summary(usn, min_required_pct=min_pct)
        if summary and not summary["is_compliant"]:
            trend_info = get_student_predictive_trend(usn)
            at_risk_list.append({
                "USN": usn,
                "Name": summary["name"],
                "Department": summary["department"],
                "Email": summary.get("email") or f"{usn.lower()}@college.edu",
                "Total Classes": summary["total_classes"],
                "Attended": summary["total_attended"],
                "Attendance %": summary["percentage"],
                "Classes Needed for 75%": summary["needed_classes"],
                "Predictive Trend": trend_info["status_label"],
                "Trend Slope": trend_info["delta_pct"]
            })

    return pd.DataFrame(at_risk_list)


# ==========================================
# 13. REPORT EXPORT QUERIES
# ==========================================
def export_attendance_records(subject_code: str = None, usn: str = None, start_date: str = None, end_date: str = None):
    """Filter attendance records for Excel/CSV export."""
    import pandas as pd
    conn = connect_db()
    query = """
        SELECT
            a.id as Record_ID,
            a.date as Date,
            a.time as Time,
            a.usn as USN,
            s.name as Student_Name,
            s.department as Department,
            s.year as Year,
            COALESCE(sub.name, a.subject_code) as Subject,
            a.status as Status,
            a.marked_by as Marked_By,
            a.remarks as Remarks
        FROM attendance a
        JOIN students s ON a.usn = s.usn
        LEFT JOIN subjects sub ON a.subject_code = sub.code
        WHERE 1=1
    """
    params = []
    if subject_code and subject_code != "ALL":
        query += " AND a.subject_code = ?"
        params.append(subject_code)
    if usn and usn.strip():
        query += " AND a.usn = ?"
        params.append(usn.strip().upper())
    if start_date:
        query += " AND a.date >= ?"
        params.append(start_date)
    if end_date:
        query += " AND a.date <= ?"
        params.append(end_date)

    query += " ORDER BY a.date DESC, a.time DESC"

    try:
        return pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()


# ==========================================
# 14. LEGACY STUDENT & CLEANUP HELPERS
# ==========================================
def add_student(name: str, usn: str, department: str, year: str, face_image_path: str = None, approval_status: str = "Pending", quality_score: float = 0.0, is_encrypted: int = 0, email: str = None) -> bool:
    """Register student in database."""
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            INSERT INTO students
            (name, usn, department, year, face_image_path, approval_status, quality_score, is_encrypted, email)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (name, usn, department, year, face_image_path, approval_status, quality_score, is_encrypted, email))
        conn.commit()
        log_audit(name, "STUDENT_REGISTERED", usn, f"Department: {department}, Year: {year}")
        return True
    except sqlite3.IntegrityError:
        conn.rollback()
        return False
    finally:
        conn.close()


def get_students():
    """Retrieve all students as DataFrame."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("SELECT usn, name, department, year, approval_status, quality_score, email FROM students ORDER BY name", conn)
    finally:
        conn.close()


def get_student_by_usn(usn: str):
    """Retrieve student dictionary by USN."""
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT usn, name, department, year, face_image_path, approval_status, quality_score, is_encrypted, email
        FROM students
        WHERE usn = ?
    """, (usn.strip().upper(),))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "usn": row[0], "name": row[1], "department": row[2], "year": row[3],
            "face_image_path": row[4], "approval_status": row[5], "quality_score": row[6],
            "is_encrypted": row[7], "email": row[8]
        }
    return None


def count_student_attendance(usn: str) -> int:
    """Return count of attendance entries for a USN."""
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(*) FROM attendance WHERE usn = ?", (usn,))
    count = cursor.fetchone()[0]
    conn.close()
    return count


def get_pending_students():
    """Retrieve pending students awaiting approval."""
    import pandas as pd
    conn = connect_db()
    try:
        return pd.read_sql_query("SELECT usn, name, department, year, face_image_path, quality_score FROM students WHERE approval_status = 'Pending' ORDER BY name", conn)
    finally:
        conn.close()


def update_student_status(usn: str, status: str, actor: str = "admin") -> bool:
    """Approve or reject a student."""
    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("UPDATE students SET approval_status = ? WHERE usn = ?", (status, usn))
        conn.commit()
        log_audit(actor, f"STUDENT_{status.upper()}", usn, f"Student status changed to {status}")
        return True
    except Exception as e:
        logger.error(f"Error updating status for {usn}: {e}")
        return False
    finally:
        conn.close()


def get_attendance(selected_date: str = None):
    """Retrieve attendance records with session and subject information."""
    import pandas as pd
    conn = connect_db()
    query = """
        SELECT
            students.name,
            attendance.usn,
            students.department,
            COALESCE(subjects.name, attendance.subject_code) as subject,
            attendance.date,
            attendance.time,
            attendance.status,
            attendance.marked_by,
            attendance.remarks
        FROM attendance
        INNER JOIN students ON attendance.usn = students.usn
        LEFT JOIN subjects ON attendance.subject_code = subjects.code
        WHERE students.approval_status = 'Approved'
    """
    try:
        if selected_date:
            return pd.read_sql_query(query + " AND attendance.date = ? ORDER BY attendance.time DESC", conn, params=(selected_date,))
        return pd.read_sql_query(query + " ORDER BY attendance.date DESC, attendance.time DESC", conn)
    finally:
        conn.close()


def delete_student_data(usn: str, actor: str = "student") -> tuple[bool, str]:
    """Privacy compliance: permanently erase all records for a student."""
    student = get_student_by_usn(usn)
    if not student:
        return False, f"No student found with USN '{usn}'."

    conn = connect_db()
    cursor = conn.cursor()
    try:
        cursor.execute("DELETE FROM attendance WHERE usn = ?", (usn,))
        cursor.execute("DELETE FROM students WHERE usn = ?", (usn,))
        conn.commit()
    except Exception as e:
        conn.rollback()
        return False, str(e)
    finally:
        conn.close()

    try:
        img_path = student["face_image_path"]
        if img_path:
            p = Path(img_path)
            if not p.is_absolute():
                p = BASE_DIR / p
            if p.exists() and p.is_file():
                p.unlink()

        multi_dir = BASE_DIR / "dataset" / "faces" / usn
        if multi_dir.exists() and multi_dir.is_dir():
            shutil.rmtree(multi_dir, ignore_errors=True)
    except Exception as e:
        logger.warning(f"Error purging image files for {usn}: {e}")

    try:
        from train_model import remove_student_embedding
        remove_student_embedding(usn)
    except Exception as e:
        logger.warning(f"Error removing embedding for {usn}: {e}")

    log_audit(actor, "BIOMETRIC_DATA_PURGED", usn, "Permanent data erasure executed (DPDP/GDPR compliant)")
    return True, f"All biometric face photographs, attendance logs, and profile records for USN '{usn}' have been permanently deleted."


# Run migrations on import
create_table()

if __name__ == "__main__":
    print(f"Database initialized at: {DB_PATH}")
    print("Phase 4 tables & analytics queries ready.")
