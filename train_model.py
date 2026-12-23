"""
Face Recognition Model Training & Incremental Embedding Management.
Uses OpenCV YuNet (detection) and SFace (feature extraction).
Supports multi-sample centroid embedding (averaging 5 photo angles) for superior accuracy,
incremental embedding enrollment upon student approval, and batch retraining.
"""

import cv2
import numpy as np
import sqlite3
import logging
from pathlib import Path
from database import DB_PATH, BASE_DIR, log_audit

# Directory configurations
MODEL_DIR = BASE_DIR / "models"
TRAINER_DIR = BASE_DIR / "trainer"
TRAINER_DIR.mkdir(parents=True, exist_ok=True)

EMBEDDINGS_FILE = TRAINER_DIR / "face_embeddings.npz"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

logger = logging.getLogger("SmartAttendance.Train")


def get_detector(input_size=(320, 320)):
    """Initialize OpenCV YuNet Face Detector."""
    if not YUNET_PATH.exists():
        raise FileNotFoundError(f"YuNet ONNX model not found at {YUNET_PATH}")
    return cv2.FaceDetectorYN_create(
        str(YUNET_PATH),
        "",
        input_size
    )


def get_recognizer():
    """Initialize OpenCV SFace Face Recognizer."""
    if not SFACE_PATH.exists():
        raise FileNotFoundError(f"SFace ONNX model not found at {SFACE_PATH}")
    return cv2.FaceRecognizerSF_create(
        str(SFACE_PATH),
        ""
    )


def extract_face_embedding(image_input):
    """
    Extract a normalized 128-d face embedding from an image path, bytes, or numpy array.
    Returns: (embedding_array_128d, None) on success or (None, error_message) on failure.
    """
    if isinstance(image_input, (str, Path)):
        img_path = Path(image_input)
        if not img_path.is_absolute():
            img_path = BASE_DIR / img_path
        if not img_path.exists():
            return None, f"Image file not found: {img_path}"

        # Support reading encrypted or plaintext image
        try:
            from security_utils import decrypt_face_image
            raw_bytes = img_path.read_bytes()
            decrypted = decrypt_face_image(raw_bytes)
            file_bytes = np.asarray(bytearray(decrypted), dtype=np.uint8)
            image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        except Exception:
            image = cv2.imread(str(img_path))

        if image is None:
            return None, f"Unable to decode image: {img_path}"

    elif isinstance(image_input, bytes):
        from security_utils import decrypt_face_image
        decrypted = decrypt_face_image(image_input)
        file_bytes = np.asarray(bytearray(decrypted), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return None, "Unable to decode image bytes."

    elif isinstance(image_input, np.ndarray):
        image = image_input

    elif hasattr(image_input, "getvalue"):
        file_bytes = np.asarray(bytearray(image_input.getvalue()), dtype=np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        if image is None:
            return None, "Unable to decode uploaded image."

    else:
        return None, "Invalid image input type."

    height, width = image.shape[:2]
    detector = get_detector((width, height))
    recognizer = get_recognizer()

    _, faces = detector.detect(image)
    if faces is None or len(faces) == 0:
        return None, "No face detected in the photograph."

    # Select the largest face by bounding box area
    face = max(faces, key=lambda f: f[2] * f[3])

    # Align and crop face
    aligned_face = recognizer.alignCrop(image, face)

    # Extract 128-d feature vector
    feature = recognizer.feature(aligned_face)

    # L2 Normalization
    normalized_feature = cv2.normalize(feature, None, norm_type=cv2.NORM_L2)
    embedding = normalized_feature.flatten().astype(np.float32)

    return embedding, None


def extract_multi_sample_embedding(image_inputs: list) -> tuple[np.ndarray, str]:
    """
    Extract and average embeddings across multiple photo samples (e.g. 5 angles).
    Computes a centroid embedding vector and normalizes it to unit length.
    Significantly increases recognition accuracy under varying pose and lighting.
    """
    valid_embeddings = []
    errors = []

    for idx, img in enumerate(image_inputs):
        emb, err = extract_face_embedding(img)
        if emb is not None:
            valid_embeddings.append(emb)
        else:
            errors.append(f"Sample {idx+1}: {err}")

    if not valid_embeddings:
        return None, f"No valid faces extracted from samples ({'; '.join(errors)})"

    # Compute centroid (mean vector)
    centroid = np.mean(valid_embeddings, axis=0)
    norm = np.linalg.norm(centroid)
    if norm == 0:
        return None, "Centroid norm is zero."

    normalized_centroid = (centroid / norm).astype(np.float32)
    logger.info(f"Multi-sample enrollment: Averaged {len(valid_embeddings)} face embeddings into centroid.")
    return normalized_centroid, None


def add_or_update_student_embedding(usn: str, image_input) -> tuple[bool, str]:
    """
    Incrementally add or update a single approved student's face embedding
    without retraining the entire student database.
    Accepts either a single image path or a list of image paths/samples.
    """
    if isinstance(image_input, (list, tuple)):
        embedding, err_msg = extract_multi_sample_embedding(image_input)
    else:
        embedding, err_msg = extract_face_embedding(image_input)

    if embedding is None:
        logger.warning(f"Failed to extract face embedding for {usn}: {err_msg}")
        return False, err_msg

    embeddings_list = []
    labels_list = []

    # Load existing embeddings if present
    if EMBEDDINGS_FILE.exists():
        try:
            data = np.load(EMBEDDINGS_FILE)
            old_embeddings = data.get("embeddings")
            old_labels = data.get("labels")
            if old_embeddings is not None and old_labels is not None and len(old_labels) > 0:
                embeddings_list = [emb for emb in old_embeddings]
                labels_list = [str(lbl) for lbl in old_labels]
        except Exception as e:
            logger.error(f"Error reading existing embeddings file: {e}")

    # Check if USN is already registered: update or append
    if usn in labels_list:
        idx = labels_list.index(usn)
        embeddings_list[idx] = embedding
        action_verb = "updated"
    else:
        embeddings_list.append(embedding)
        labels_list.append(str(usn))
        action_verb = "added"

    # Save compressed archive
    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=np.array(embeddings_list, dtype=np.float32),
        labels=np.array(labels_list, dtype=str)
    )

    log_audit("SYSTEM", "EMBEDDING_UPDATED", usn, f"Face embedding incrementally {action_verb} ({len(labels_list)} total faces)")
    logger.info(f"Incrementally {action_verb} face embedding for USN: {usn}. Total faces: {len(labels_list)}")
    return True, f"Face embedding {action_verb} successfully. Total approved faces: {len(labels_list)}."


def remove_student_embedding(usn: str) -> tuple[bool, str]:
    """
    Remove a student's embedding from trainer/face_embeddings.npz.
    """
    if not EMBEDDINGS_FILE.exists():
        return True, "No embeddings file to remove from."

    try:
        data = np.load(EMBEDDINGS_FILE)
        old_embeddings = data.get("embeddings")
        old_labels = data.get("labels")

        if old_labels is None or len(old_labels) == 0:
            return True, "No registered faces in embeddings file."

        labels_list = [str(lbl) for lbl in old_labels]
        if usn not in labels_list:
            return True, f"USN {usn} was not in face embeddings."

        idx = labels_list.index(usn)
        new_embeddings = np.delete(old_embeddings, idx, axis=0)
        new_labels = np.delete(old_labels, idx, axis=0)

        np.savez_compressed(
            EMBEDDINGS_FILE,
            embeddings=new_embeddings.astype(np.float32),
            labels=new_labels.astype(str)
        )

        log_audit("SYSTEM", "EMBEDDING_REMOVED", usn, f"Removed face embedding. Remaining: {len(new_labels)}")
        logger.info(f"Removed embedding for {usn}. Remaining: {len(new_labels)}")
        return True, f"Face embedding removed for {usn}."

    except Exception as e:
        logger.error(f"Error removing face embedding for {usn}: {e}")
        return False, str(e)


def train_all_embeddings() -> tuple[bool, str]:
    """
    Complete batch training of all approved students.
    Used for full synchronization or rebuilding the embeddings archive.
    """
    logger.info("Starting complete batch face recognition training...")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    try:
        cursor.execute("""
            SELECT usn, face_image_path
            FROM students
            WHERE approval_status = 'Approved'
        """)
        students = cursor.fetchall()
    finally:
        conn.close()

    embeddings = []
    labels = []
    skipped = []

    for usn, image_path in students:
        if not image_path:
            skipped.append((usn, "No photo path recorded"))
            continue

        full_img_path = Path(image_path)
        if not full_img_path.is_absolute():
            full_img_path = BASE_DIR / full_img_path

        emb, err = extract_face_embedding(full_img_path)
        if emb is not None:
            embeddings.append(emb)
            labels.append(str(usn))
            logger.info(f"Extracted face embedding for: {usn}")
        else:
            skipped.append((usn, err))
            logger.warning(f"Could not extract face embedding for {usn}: {err}")

    # Save to disk
    if embeddings:
        saved_embeddings = np.array(embeddings, dtype=np.float32)
        saved_labels = np.array(labels, dtype=str)
    else:
        saved_embeddings = np.empty((0, 128), dtype=np.float32)
        saved_labels = np.array([], dtype=str)

    np.savez_compressed(
        EMBEDDINGS_FILE,
        embeddings=saved_embeddings,
        labels=saved_labels
    )

    log_audit("SYSTEM", "BATCH_RETRAIN", "ALL", f"Trained {len(embeddings)} faces, skipped {len(skipped)}")
    logger.info(f"Batch training complete. Successfully trained {len(embeddings)} students.")

    summary = f"Trained {len(embeddings)} student faces."
    if skipped:
        summary += f" Skipped {len(skipped)} students with errors."
    return True, summary


# Command-line execution fallback
if __name__ == "__main__":
    print(f"Connecting to database at {DB_PATH}")
    success, message = train_all_embeddings()
    print(message)
