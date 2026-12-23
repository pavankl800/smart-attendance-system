"""
Authentication and Role-Based Access Control (RBAC) Module.
Supports distinct portals and credential verification for:
  1. Administrator (PBKDF2 hash, rate limiting, lockout)
  2. Faculty (Faculty ID + Password verification, session management)
  3. Student (USN verification for self-service attendance analytics)
"""

import streamlit as st
import time
from database import (
    verify_admin_login,
    update_admin_password,
    get_admin_user,
    verify_faculty_login,
    get_student_by_usn,
    log_audit
)


def init_session_state():
    """Ensure all RBAC authentication session variables exist."""
    defaults = {
        "role": None,  # 'admin', 'faculty', 'student', or None
        "admin_logged_in": False,
        "admin_username": None,
        "faculty_logged_in": False,
        "faculty_id": None,
        "faculty_name": None,
        "faculty_dept": None,
        "student_logged_in": False,
        "student_usn": None,
        "student_name": None,
        "user_name": "Guest"
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_session_state()


def admin_login():
    """Render admin login form with rate limiting and lockout enforcement."""
    st.markdown("### 🔐 Institutional Administrator Login")
    st.caption("Administrator portal for student approvals, biometric key management, and audit inspection.")

    user_info = get_admin_user("admin")
    is_locked = False
    lock_msg = ""
    if user_info and user_info["locked_until"]:
        from datetime import datetime
        try:
            lockout_time = datetime.strptime(user_info["locked_until"], "%Y-%m-%d %H:%M:%S")
            now = datetime.now()
            if now < lockout_time:
                remaining_sec = int((lockout_time - now).total_seconds())
                is_locked = True
                lock_msg = f"⛔ Account temporarily locked due to repeated failed attempts. Please wait {remaining_sec} seconds."
        except ValueError:
            pass

    if is_locked:
        st.error(lock_msg)
        time.sleep(1)
        if st.button("🔄 Check Lockout Status"):
            st.rerun()
        return False

    st.markdown("""
    <div style="background: #EFF6FF; border: 1px solid #BFDBFE; border-radius: 12px; padding: 12px 16px; margin-bottom: 16px; font-size: 0.88rem; color: #1E40AF;">
        🔑 <strong>Default Admin Credentials:</strong> Username: <code>admin</code> &bull; Password: <code>admin123</code>
    </div>
    """, unsafe_allow_html=True)

    with st.form("admin_login_form"):
        username = st.text_input("Admin Username", value="admin")
        password = st.text_input("Admin Password", type="password")

        login_button = st.form_submit_button("Sign In as Administrator", type="primary", use_container_width=True)

        if login_button:
            if not username.strip() or not password.strip():
                st.warning("Please enter username and password.")
                return False

            success, message = verify_admin_login(username.strip(), password)
            if success:
                st.session_state["role"] = "admin"
                st.session_state["admin_logged_in"] = True
                st.session_state["admin_username"] = username.strip()
                st.session_state["user_name"] = "Administrator"
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    return st.session_state.get("admin_logged_in", False)


def faculty_login():
    """Render faculty login form."""
    st.markdown("### 👨‍🏫 Faculty Operations Portal")
    st.caption("Sign in to launch live class sessions, conduct attendance, and record verified manual overrides.")

    st.markdown("""
    <div style="background: #ECFDF5; border: 1px solid #A7F3D0; border-radius: 12px; padding: 12px 16px; margin-bottom: 16px; font-size: 0.88rem; color: #065F46;">
        👨‍🏫 <strong>Demo Faculty Credentials:</strong> Faculty ID: <code>FAC001</code> &bull; Password: <code>Faculty@123</code>
    </div>
    """, unsafe_allow_html=True)

    with st.form("faculty_login_form"):
        faculty_id = st.text_input("Faculty ID (e.g. FAC001)", value="FAC001")
        password = st.text_input("Password", type="password")

        submit = st.form_submit_button("Sign In to Faculty Portal", type="primary", use_container_width=True)

        if submit:
            if not faculty_id.strip() or not password.strip():
                st.warning("Please enter both Faculty ID and Password.")
            else:
                success, fac_data, msg = verify_faculty_login(faculty_id.strip(), password)
                if success:
                    st.session_state["role"] = "faculty"
                    st.session_state["faculty_logged_in"] = True
                    st.session_state["faculty_id"] = fac_data["faculty_id"]
                    st.session_state["faculty_name"] = fac_data["name"]
                    st.session_state["faculty_dept"] = fac_data["department"]
                    st.session_state["user_name"] = fac_data["name"]
                    st.success(f"Welcome, {fac_data['name']}!")
                    st.rerun()
                else:
                    st.error(msg)


def student_login():
    """Render student self-service portal login using University Seat Number (USN)."""
    st.markdown("### 🎓 Student Attendance Portal")
    st.caption("Inspect your subject-wise attendance percentage, examination eligibility, and digital QR pass.")

    with st.form("student_login_form"):
        usn_input = st.text_input("Enter your University Seat Number (USN)", placeholder="e.g. 1RV21CS001")
        submit = st.form_submit_button("Access My Attendance Records", type="primary", use_container_width=True)

        if submit:
            clean_usn = usn_input.strip().upper()
            if not clean_usn:
                st.warning("Please enter your USN.")
            else:
                student = get_student_by_usn(clean_usn)
                if student:
                    st.session_state["role"] = "student"
                    st.session_state["student_logged_in"] = True
                    st.session_state["student_usn"] = clean_usn
                    st.session_state["student_name"] = student["name"]
                    st.session_state["user_name"] = student["name"]
                    log_audit(student["name"], "STUDENT_PORTAL_ACCESS", clean_usn, "Student accessed personal attendance dashboard")
                    st.success(f"Welcome, {student['name']}!")
                    st.rerun()
                else:
                    st.error(f"USN '{clean_usn}' is not registered in the system. Please register first.")


def admin_change_password_ui():
    """Render password change form for authenticated admin."""
    st.subheader("🔑 Change Admin Password")
    st.caption("Update your password securely. Password must be at least 8 characters long.")

    username = st.session_state.get("admin_username", "admin")

    with st.form("change_password_form"):
        current_password = st.text_input("Current Password", type="password")
        new_password = st.text_input("New Password (min 8 characters)", type="password")
        confirm_password = st.text_input("Confirm New Password", type="password")

        submit = st.form_submit_button("Update Password", use_container_width=True)

        if submit:
            if not current_password or not new_password or not confirm_password:
                st.error("Please fill in all fields.")
            elif new_password != confirm_password:
                st.error("New password and confirmation do not match.")
            elif len(new_password) < 8:
                st.error("New password must be at least 8 characters long.")
            elif new_password == current_password:
                st.warning("New password must be different from current password.")
            else:
                success, msg = update_admin_password(username, current_password, new_password)
                if success:
                    st.success(msg)
                else:
                    st.error(msg)


def logout():
    """Universal logout handler for Admin, Faculty, and Students."""
    user = st.session_state.get("user_name", "User")
    role = st.session_state.get("role", "Unknown")
    log_audit(user, f"{role.upper()}_LOGOUT", user, f"{role} logged out")

    # Reset all session states
    st.session_state["role"] = None
    st.session_state["admin_logged_in"] = False
    st.session_state["admin_username"] = None
    st.session_state["faculty_logged_in"] = False
    st.session_state["faculty_id"] = None
    st.session_state["faculty_name"] = None
    st.session_state["faculty_dept"] = None
    st.session_state["student_logged_in"] = False
    st.session_state["student_usn"] = None
    st.session_state["student_name"] = None
    st.session_state["user_name"] = "Guest"
    st.rerun()


# Legacy aliases for backward compatibility
admin_logout = logout
