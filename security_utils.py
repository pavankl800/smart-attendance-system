"""
Security, Cryptography & Biometric Quality Assurance Utilities.
Handles AES file encryption for face photos, image quality validation
(blur, illumination, face count), and duplicate face detection.
"""

import cv2
import numpy as np
import logging
from pathlib import Path
from database import BASE_DIR, log_audit

logger = logging.getLogger("SmartAttendance.Security")

# ==========================================
# 1. AES FERNET BIOMETRIC ENCRYPTION
# ==========================================
KEY_FILE = BASE_DIR / ".encryption_key"


def get_or_create_cipher():
    """
    Load or generate an AES-128-CBC Fernet encryption key.
    Stores the key locally in .encryption_key.
    """
    try:
        from cryptography.fernet import Fernet
        if not KEY_FILE.exists():
            key = Fernet.generate_key()
            KEY_FILE.write_bytes(key)
            logger.info("Generated new local encryption key for biometric data.")
        else:
            key = KEY_FILE.read_bytes()
        return Fernet(key)
    except ImportError:
        logger.warning("cryptography package not installed. Using unencrypted storage.")
        return None
    except Exception as e:
        logger.error(f"Error initializing encryption cipher: {e}")
        return None


def encrypt_face_image(image_bytes: bytes) -> bytes:
    """Encrypt raw image bytes using AES-Fernet."""
    cipher = get_or_create_cipher()
    if cipher is None:
        return image_bytes
    try:
        return cipher.encrypt(image_bytes)
    except Exception as e:
        logger.error(f"Encryption failed: {e}")
        return image_bytes


def decrypt_face_image(encrypted_bytes: bytes) -> bytes:
    """Decrypt AES-Fernet encrypted bytes back to raw image bytes."""
    cipher = get_or_create_cipher()
    if cipher is None:
        return encrypted_bytes
    try:
        return cipher.decrypt(encrypted_bytes)
    except Exception:
        # If decryption fails, data may already be unencrypted plaintext
        return encrypted_bytes


# ==========================================
# 2. IMAGE QUALITY VERIFICATION
# ==========================================
def assess_image_quality(image_input, min_blur_var: float = 60.0, min_brightness: float = 45.0, max_brightness: float = 215.0):
    """
    Assess quality of a captured photo before accepting registration:
    1. Single face check (reject 0 or >1 faces)
    2. Blur check via Laplacian variance
    3. Illumination / lighting check
    4. Minimum face size check
    Returns: (is_passed: bool, metrics: dict, message: str)
    """
    if isinstance(image_input, (str, Path)):
        img = cv2.imread(str(image_input))
    elif isinstance(image_input, np.ndarray):
        img = image_input
    elif hasattr(image_input, "getvalue"):
        # Streamlit UploadedFile or CameraInput
        file_bytes = np.asarray(bytearray(image_input.getvalue()), dtype=np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    else:
        return False, {}, "Unsupported image format."

    if img is None:
        return False, {}, "Unable to decode image."

    height, width = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Blur Detection (Laplacian Variance)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # 2. Illumination / Brightness (Mean Pixel Intensity)
    brightness_score = float(np.mean(gray))

    # 3. Face Detection & Landmark Extraction using YuNet
    from train_model import get_detector
    detector = get_detector((width, height))
    _, faces = detector.detect(img)

    face_count = 0 if faces is None else len(faces)

    metrics = {
        "blur_score": round(blur_score, 1),
        "brightness": round(brightness_score, 1),
        "face_count": face_count,
        "width": width,
        "height": height
    }

    # Evaluate checks
    if face_count == 0:
        return False, metrics, "No face detected. Please position your face clearly in the frame."
    if face_count > 1:
        return False, metrics, f"Multiple faces detected ({face_count}). Only one person is allowed during registration."

    # Analyze primary face dimensions
    primary_face = faces[0]
    fx, fy, fw, fh = primary_face[:4].astype(int)
    face_area_ratio = (fw * fh) / (width * height)
    metrics["face_area_ratio"] = round(face_area_ratio, 3)

    if fw < 70 or fh < 70 or face_area_ratio < 0.05:
        return False, metrics, "Face is too small or too far away. Please move closer to the camera."

    if blur_score < min_blur_var:
        return False, metrics, f"Image is too blurry (Sharpness: {blur_score:.1f}, Min: {min_blur_var}). Hold still and check lighting."

    if brightness_score < min_brightness:
        return False, metrics, f"Image is too dark (Brightness: {brightness_score:.1f}, Min: {min_brightness}). Please face towards a light source."

    if brightness_score > max_brightness:
        return False, metrics, f"Image is overexposed/too bright (Brightness: {brightness_score:.1f}, Max: {max_brightness}). Avoid harsh background glare."

    return True, metrics, "✓ Quality check passed! Clear, well-lit single face detected."


# ==========================================
# 3. DUPLICATE FACE CHECK
# ==========================================
def check_duplicate_face(candidate_embedding: np.ndarray, threshold: float = 0.40):
    """
    Check if a candidate face embedding matches an already registered student.
    Prevents the same individual from enrolling under multiple USNs.
    Returns: (is_duplicate: bool, matched_usn: str, match_score: float)
    """
    from train_model import EMBEDDINGS_FILE
    if not EMBEDDINGS_FILE.exists():
        return False, None, 0.0

    try:
        data = np.load(EMBEDDINGS_FILE)
        embeddings = data.get("embeddings")
        labels = data.get("labels")

        if embeddings is None or labels is None or len(labels) == 0:
            return False, None, 0.0

        # Normalize candidate
        candidate_norm = np.linalg.norm(candidate_embedding)
        if candidate_norm == 0:
            return False, None, 0.0
        norm_candidate = candidate_embedding / candidate_norm

        # Compute cosine similarities
        scores = np.dot(embeddings, norm_candidate)
        best_idx = int(np.argmax(scores))
        best_score = float(scores[best_idx])

        if best_score >= threshold:
            matched_usn = str(labels[best_idx])
            logger.warning(f"Duplicate face detected! Candidate matched enrolled USN {matched_usn} (score={best_score:.3f})")
            return True, matched_usn, best_score

        return False, None, best_score

    except Exception as e:
        logger.error(f"Error checking duplicate face: {e}")
        return False, None, 0.0
