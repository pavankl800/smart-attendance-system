"""
QR-Code Biometric Fallback Authentication Engine.
Generates cryptographically signed QR Attendance Passes per student and provides
scanning & validation via OpenCV's built-in cv2.QRCodeDetector.
Used as an institutional fallback when facial verification is impeded (bandages, glare).
"""

import cv2
import numpy as np
import hmac
import hashlib
import io
import logging
from pathlib import Path
from database import BASE_DIR, get_student_by_usn

logger = logging.getLogger("SmartAttendance.QR")

SECRET_KEY_FILE = BASE_DIR / ".encryption_key"


def get_hmac_secret() -> bytes:
    """Load or generate a consistent secret key for HMAC QR signing."""
    if SECRET_KEY_FILE.exists():
        return SECRET_KEY_FILE.read_bytes()[:32]
    return b"INSTITUTIONAL_SMART_ATTENDANCE_SECRET_KEY_2026"


def generate_qr_token(usn: str) -> str:
    """
    Generate a tamper-evident, cryptographically signed token string for a student USN.
    Format: 'PASS:USN:SIGNATURE'
    """
    clean_usn = usn.strip().upper()
    secret = get_hmac_secret()
    sig = hmac.new(secret, clean_usn.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
    return f"PASS:{clean_usn}:{sig}"


def verify_qr_token(token: str) -> tuple[bool, str]:
    """
    Verify the cryptographic signature of a scanned QR token.
    Returns: (is_valid: bool, usn: str)
    """
    try:
        parts = token.strip().split(":")
        if len(parts) != 3 or parts[0] != "PASS":
            return False, "Invalid QR pass format."

        usn = parts[1]
        received_sig = parts[2]
        secret = get_hmac_secret()
        expected_sig = hmac.new(secret, usn.encode("utf-8"), hashlib.sha256).hexdigest()[:16]

        if hmac.compare_digest(received_sig, expected_sig):
            return True, usn
        return False, "QR pass signature verification failed (tampered or expired)."
    except Exception as e:
        logger.error(f"Error verifying QR token: {e}")
        return False, str(e)


def generate_qr_pass_image(usn: str) -> bytes:
    """
    Generate a high-contrast QR Code PNG image for a student pass.
    Uses qrcode library if available, with a graceful OpenCV fallback.
    """
    clean_usn = usn.strip().upper()
    token = generate_qr_token(clean_usn)

    try:
        import qrcode
        qr = qrcode.QRCode(
            version=1,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=3,
        )
        qr.add_data(token)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        # Graceful pure-OpenCV fallback badge if qrcode package is missing
        canvas = np.full((320, 320, 3), 255, dtype=np.uint8)
        cv2.rectangle(canvas, (20, 20), (300, 300), (0, 0, 0), 4)
        cv2.putText(canvas, "DIGITAL PASS", (50, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.putText(canvas, f"USN: {clean_usn}", (40, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 180), 2)
        cv2.putText(canvas, f"SIG: {token.split(':')[-1]}", (40, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 100, 100), 1)
        cv2.putText(canvas, "Smart Attendance System", (40, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 0), 1)
        _, enc = cv2.imencode(".png", canvas)
        return enc.tobytes()


def decode_qr_image(image_input) -> tuple[bool, str, str]:
    """
    Detect and decode a QR code image using OpenCV's built-in cv2.QRCodeDetector.
    Accepts image path, bytes, or numpy ndarray.
    Returns: (success: bool, usn: str, message: str)
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
    elif isinstance(image_input, np.ndarray):
        img = image_input
    elif hasattr(image_input, "getvalue"):
        file_bytes = np.asarray(bytearray(image_input.getvalue()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    elif isinstance(image_input, bytes):
        file_bytes = np.asarray(bytearray(image_input), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        return False, "", "Invalid image input format."

    if img is None:
        return False, "", "Unable to decode image."

    detector = cv2.QRCodeDetector()
    decoded_text, points, _ = detector.detectAndDecode(img)

    if not decoded_text:
        return False, "", "No QR Code detected in image."

    is_valid, res = verify_qr_token(decoded_text)
    if is_valid:
        student = get_student_by_usn(res)
        name = student["name"] if student else "Enrolled Student"
        return True, res, f"✓ Verified QR Pass for {name} ({res})"
    else:
        return False, "", f"Invalid QR Pass: {res}"
