"""
Analytics, Data Visualization, Report Exporting & Alert Dispatcher Module.
Phase 4/5: Generates interactive Plotly dashboards (daily trends, subject comparisons,
department distribution, weekday/period heatmaps) with automatic fallback to native
Streamlit charts if Plotly is not yet installed.
"""

import io
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import pandas as pd
import numpy as np
import logging
from datetime import datetime, timedelta

from database import (
    connect_db,
    get_system_setting,
    set_system_setting,
    get_at_risk_students,
    log_audit
)

logger = logging.getLogger("SmartAttendance.Analytics")

# Optional Plotly check for graceful fallback
try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False
    logger.warning("Plotly is not installed. Native chart fallback enabled.")


# ==========================================
# 1. INTERACTIVE PLOTLY VISUALIZATIONS (WITH GRACEFUL FALLBACK)
# ==========================================
def create_daily_trend_chart():
    """
    Generate an interactive Plotly Area/Line chart of daily attendance trends.
    Returns: (fig, is_plotly: bool, fallback_df: pd.DataFrame)
    """
    conn = connect_db()
    try:
        df = pd.read_sql_query("""
            SELECT date, status, COUNT(*) as count
            FROM attendance
            WHERE status IN ('Present', 'Late')
            GROUP BY date, status
            ORDER BY date ASC
        """, conn)
    finally:
        conn.close()

    if df.empty:
        return None, HAS_PLOTLY, pd.DataFrame()

    pivot_df = df.pivot(index="date", columns="status", values="count").fillna(0).reset_index()

    if not HAS_PLOTLY:
        return None, False, pivot_df

    fig = go.Figure()

    if "Present" in pivot_df.columns:
        fig.add_trace(go.Scatter(
            x=pivot_df["date"],
            y=pivot_df["Present"],
            mode="lines+markers",
            name="On-Time (Present)",
            line=dict(color="#10B981", width=3),
            marker=dict(size=8, symbol="circle"),
            fill="tozeroy",
            fillcolor="rgba(16, 185, 129, 0.12)"
        ))

    if "Late" in pivot_df.columns:
        fig.add_trace(go.Scatter(
            x=pivot_df["date"],
            y=pivot_df["Late"],
            mode="lines+markers",
            name="Late Arrivals",
            line=dict(color="#F59E0B", width=2.5, dash="dot"),
            marker=dict(size=7, symbol="diamond")
        ))

    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        title=dict(text="<b>Daily Student Attendance Trend</b>", font=dict(size=15, color="#0F172A")),
        xaxis=dict(title="Date", showgrid=True, gridcolor="#F1F5F9"),
        yaxis=dict(title="Total Attendees", showgrid=True, gridcolor="#F1F5F9"),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=30, r=30, t=50, b=30),
        height=380,
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        template="plotly_white"
    )
    return fig, True, pivot_df


def create_subject_comparison_chart():
    """
    Generate a grouped bar chart comparing attendance volume across subjects.
    Returns: (fig, is_plotly: bool, fallback_df: pd.DataFrame)
    """
    conn = connect_db()
    try:
        df = pd.read_sql_query("""
            SELECT
                COALESCE(sub.name, a.subject_code) as subject,
                a.status,
                COUNT(*) as count
            FROM attendance a
            LEFT JOIN subjects sub ON a.subject_code = sub.code
            WHERE a.status IN ('Present', 'Late')
            GROUP BY subject, a.status
            ORDER BY count DESC
        """, conn)
    finally:
        conn.close()

    if df.empty:
        return None, HAS_PLOTLY, pd.DataFrame()

    if not HAS_PLOTLY:
        pivot_subj = df.pivot(index="subject", columns="status", values="count").fillna(0)
        return None, False, pivot_subj

    fig = px.bar(
        df,
        x="subject",
        y="count",
        color="status",
        barmode="group",
        color_discrete_map={"Present": "#10B981", "Late": "#F59E0B"},
        title="<b>Subject-Wise Attendance Volume (Present vs. Late)</b>",
        labels={"subject": "Academic Course", "count": "Student Check-ins", "status": "Arrival Status"}
    )
    fig.update_layout(
        font=dict(family="Plus Jakarta Sans, sans-serif"),
        title=dict(font=dict(size=15, color="#0F172A")),
        xaxis=dict(tickangle=-25, showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#F1F5F9"),
        height=380,
        margin=dict(l=30, r=30, t=50, b=60),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        template="plotly_white"
    )
    return fig, True, df


def create_department_pie_chart():
    """
    Generate an interactive Donut chart showing overall attendance share by Department.
    Returns: (fig, is_plotly: bool, fallback_df: pd.DataFrame)
    """
    conn = connect_db()
    try:
        df = pd.read_sql_query("""
            SELECT s.department, COUNT(*) as count
            FROM attendance a
            JOIN students s ON a.usn = s.usn
            GROUP BY s.department
            ORDER BY count DESC
        """, conn)
    finally:
        conn.close()

    if df.empty:
        return None, HAS_PLOTLY, pd.DataFrame()

    if not HAS_PLOTLY:
        return None, False, df

    fig = px.pie(
        df,
        names="department",
        values="count",
        hole=0.45,
        title="<b>Department Attendance Distribution</b>",
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    fig.update_traces(textposition="inside", textinfo="percent+label")
    fig.update_layout(
        height=380,
        margin=dict(l=20, r=20, t=50, b=20),
        template="plotly_white"
    )
    return fig, True, df


def create_weekday_hour_heatmap():
    """
    Generate an attendance density heatmap: Day of Week vs. Class Period (Hour).
    Returns: (fig, is_plotly: bool, fallback_df: pd.DataFrame)
    """
    conn = connect_db()
    try:
        df = pd.read_sql_query("""
            SELECT date, time
            FROM attendance
            WHERE status IN ('Present', 'Late')
        """, conn)
    finally:
        conn.close()

    days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]
    hours = [f"{h:02d}:00" for h in range(8, 18)]

    if df.empty:
        return None, HAS_PLOTLY, pd.DataFrame()

    matrix = np.zeros((len(days), len(hours)), dtype=int)

    for _, row in df.iterrows():
        try:
            d_obj = datetime.strptime(row["date"], "%Y-%m-%d")
            w_idx = d_obj.weekday()
            t_obj = datetime.strptime(row["time"], "%H:%M:%S")
            h = t_obj.hour
            if 0 <= w_idx < len(days) and 8 <= h < 18:
                h_idx = h - 8
                matrix[w_idx, h_idx] += 1
        except Exception:
            continue

    heat_df = pd.DataFrame(matrix, index=days, columns=hours)

    if not HAS_PLOTLY:
        return None, False, heat_df

    fig = go.Figure(data=go.Heatmap(
        z=matrix,
        x=hours,
        y=days,
        colorscale="Viridis",
        hoverongaps=False,
        colorbar=dict(title="Check-ins")
    ))

    fig.update_layout(
        title="<b>Attendance Density Heatmap (Weekday vs. Class Hour)</b>",
        xaxis_title="Time of Day (Period Hour)",
        yaxis_title="Day of Week",
        height=380,
        margin=dict(l=30, r=30, t=50, b=40),
        template="plotly_white"
    )
    return fig, True, heat_df


# ==========================================
# 2. DATA EXPORT ENGINE (EXCEL & CSV)
# ==========================================
def export_dataframe_to_excel(df: pd.DataFrame) -> bytes:
    """
    Export DataFrame to a clean, professionally formatted Excel workbook (.xlsx).
    Falls back gracefully if openpyxl is not yet installed.
    """
    try:
        import openpyxl
        output = io.BytesIO()
        with pd.ExcelWriter(output, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="Attendance_Records")
            workbook = writer.book
            worksheet = writer.sheets["Attendance_Records"]
            for col in worksheet.columns:
                max_len = 0
                col_letter = col[0].column_letter
                for cell in col:
                    val_str = str(cell.value or "")
                    max_len = max(max_len, len(val_str))
                worksheet.column_dimensions[col_letter].width = max(max_len + 3, 12)
        return output.getvalue()
    except ImportError:
        logger.warning("openpyxl not installed. Returning CSV bytes as fallback.")
        return export_dataframe_to_csv(df)


def export_dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Export DataFrame to UTF-8 encoded CSV bytes."""
    return df.to_csv(index=False).encode("utf-8")


# ==========================================
# 3. AUTOMATED SMTP EMAIL ALERTS (< 75%)
# ==========================================
def send_low_attendance_email(
    student_name: str,
    student_email: str,
    usn: str,
    current_pct: float,
    needed_classes: int,
    sender_email: str = None,
    sender_password: str = None,
    smtp_host: str = "smtp.gmail.com",
    smtp_port: int = 587
) -> tuple[bool, str]:
    """
    Dispatch an automated low attendance warning email to students with < 75%.
    If SMTP credentials are not configured, performs a simulated dry-run for demo.
    """
    if not sender_email:
        sender_email = get_system_setting("smtp_sender", "attendance@college.edu")
    if not sender_password:
        sender_password = get_system_setting("smtp_password", "")

    subject = f"⚠️ URGENT: Low Attendance Warning (< 75%) - {student_name} ({usn})"

    body_html = f"""
    <html>
      <body style="font-family: Arial, sans-serif; line-height: 1.6; color: #333;">
        <div style="max-width: 600px; margin: auto; border: 1px solid #e0e0e0; border-radius: 8px; overflow: hidden;">
          <div style="background-color: #d9534f; color: white; padding: 18px; text-align: center;">
            <h2 style="margin: 0;">Institutional Attendance Warning</h2>
            <p style="margin: 5px 0 0 0;">Examination Eligibility Notification</p>
          </div>
          <div style="padding: 24px;">
            <p>Dear <b>{student_name}</b> (USN: <code>{usn}</code>),</p>
            <p>This is an automated notification from the <b>Smart Attendance Management System</b>.</p>
            <div style="background-color: #fdf7f7; border-left: 4px solid #d9534f; padding: 14px; margin: 18px 0;">
              <p style="margin: 0; font-size: 16px;">
                Your current overall attendance is: <b style="color: #d9534f; font-size: 20px;">{current_pct}%</b><br>
                Mandatory University Requirement: <b>75.0%</b>
              </p>
            </div>
            <p>
              Under university academic regulations, students with attendance below <b>75%</b>
              risk detention and disqualification from semester examinations.
            </p>
            <p style="background-color: #f0f7ff; padding: 12px; border-radius: 6px;">
              📌 <b>Recovery Action Plan:</b> You must attend the next <b>{needed_classes} consecutive classes</b>
              without absence to regain the mandatory 75% eligibility standing.
            </p>
            <p>Please contact your Faculty Advisor / Department Head immediately if you have valid medical certificates.</p>
            <hr style="border: 0; border-top: 1px solid #eee; margin: 20px 0;">
            <p style="font-size: 12px; color: #888;">
              This is an automated institutional message. Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.
            </p>
          </div>
        </div>
      </body>
    </html>
    """

    if not sender_password:
        log_audit(
            "ALERT_SYSTEM",
            "EMAIL_ALERT_SIMULATED",
            usn,
            f"Simulated alert to {student_email} (Attendance: {current_pct}%, Deficit: {needed_classes} classes)"
        )
        return True, f"Simulated alert delivered to {student_email} (Attendance: {current_pct}%, Deficit: {needed_classes} classes)."

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = student_email
        msg.attach(MIMEText(body_html, "html"))

        server = smtplib.SMTP(smtp_host, smtp_port, timeout=10)
        server.starttls()
        server.login(sender_email, sender_password)
        server.sendmail(sender_email, [student_email], msg.as_string())
        server.quit()

        log_audit("ALERT_SYSTEM", "EMAIL_ALERT_SENT", usn, f"Sent email to {student_email} ({current_pct}%)")
        return True, f"Email notification successfully dispatched to {student_email}."
    except Exception as e:
        logger.error(f"Failed to send email to {student_email}: {e}")
        return False, f"Failed to send email: {e}"


def send_batch_at_risk_alerts() -> tuple[int, int, list]:
    """
    Send low-attendance email alerts to ALL students currently below 75%.
    Returns (success_count, fail_count, detail_logs).
    """
    at_risk_df = get_at_risk_students(min_pct=75.0)
    if at_risk_df.empty:
        return 0, 0, ["No students currently below 75% threshold."]

    successes = 0
    failures = 0
    logs = []

    for _, row in at_risk_df.iterrows():
        usn = row["USN"]
        name = row["Name"]
        email = row["Email"]
        pct = row["Attendance %"]
        needed = row["Classes Needed for 75%"]

        ok, msg = send_low_attendance_email(
            student_name=name,
            student_email=email,
            usn=usn,
            current_pct=pct,
            needed_classes=needed
        )
        if ok:
            successes += 1
            logs.append(f"✓ {name} ({usn}): {msg}")
        else:
            failures += 1
            logs.append(f"❌ {name} ({usn}): {msg}")

    return successes, failures, logs
