"""
Real-time Face Recognition Video Processor for Streamlit-webrtc.
Phase 3 Features:
  1. Active challenge-response anti-spoofing / liveness detection (head yaw tracking)
  2. N-consecutive frame matching requirement before marking attendance
  3. Class Session & Subject integration: marks for active subject session
  4. Late-Arrival status detection based on elapsed session duration
  5. Live on-screen class HUD banner showing active subject and faculty
"""

import cv2
import numpy as np
import logging
from datetime import datetime
from pathlib import Path
from streamlit_webrtc import VideoProcessorBase
from database import mark_attendance, get_active_session, BASE_DIR
from liveness import LivenessSession, calculate_head_yaw, check_passive_anti_spoof

# Directory and Model paths
MODEL_DIR = BASE_DIR / "models"
TRAINER_DIR = BASE_DIR / "trainer"
EMBEDDINGS_FILE = TRAINER_DIR / "face_embeddings.npz"

YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

# Cosine similarity threshold for SFace (range: -1 to 1; >= 0.363 recommended)
THRESHOLD = 0.363

# Required consecutive matching frames to eliminate false positives
REQUIRED_CONSECUTIVE_FRAMES = 5

logger = logging.getLogger("SmartAttendance.Recognize")

# In-memory cache variables for dynamic reloading without importlib.reload
_cached_mtime = None
_cached_embeddings = np.empty((0, 128), dtype=np.float32)
_cached_labels = np.array([], dtype=str)


def load_embeddings():
    """
    Directly read and normalize face embeddings from trainer/face_embeddings.npz.
    """
    if not EMBEDDINGS_FILE.exists():
        logger.info("No face embeddings file found.")
        return (
            np.empty((0, 128), dtype=np.float32),
            np.array([], dtype=str)
        )

    try:
        data = np.load(EMBEDDINGS_FILE)
        raw_embeddings = data.get("embeddings")
        labels = data.get("labels")

        if raw_embeddings is None or labels is None or len(labels) == 0:
            return (
                np.empty((0, 128), dtype=np.float32),
                np.array([], dtype=str)
            )

        embeddings = np.asarray(raw_embeddings, dtype=np.float32)
        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            return (
                np.empty((0, 128), dtype=np.float32),
                np.array([], dtype=str)
            )

        # L2-normalize embeddings for cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = np.divide(
            embeddings,
            norms,
            out=np.zeros_like(embeddings),
            where=norms != 0
        )

        logger.info(f"Loaded {len(labels)} approved face embeddings into memory.")
        return embeddings, np.array([str(l) for l in labels])

    except Exception as error:
        logger.error(f"Error loading face embeddings from file: {error}")
        return (
            np.empty((0, 128), dtype=np.float32),
            np.array([], dtype=str)
        )


def get_known_faces():
    """
    Cached face embeddings loader. Checks the modified timestamp (mtime)
    of trainer/face_embeddings.npz. If changed on disk (e.g. after approval),
    it transparently reloads without restarting Streamlit or calling importlib.reload.
    """
    global _cached_mtime, _cached_embeddings, _cached_labels

    if not EMBEDDINGS_FILE.exists():
        if _cached_mtime is not None:
            _cached_mtime = None
            _cached_embeddings = np.empty((0, 128), dtype=np.float32)
            _cached_labels = np.array([], dtype=str)
        return _cached_embeddings, _cached_labels

    try:
        current_mtime = EMBEDDINGS_FILE.stat().st_mtime
        if _cached_mtime is None or current_mtime != _cached_mtime:
            _cached_embeddings, _cached_labels = load_embeddings()
            _cached_mtime = current_mtime
            logger.info(f"Embeddings cache refreshed (mtime={current_mtime}, count={len(_cached_labels)})")
    except Exception as err:
        logger.error(f"Error inspecting embeddings file timestamp: {err}")

    return _cached_embeddings, _cached_labels


# Initial cache warming
known_embeddings, known_labels = get_known_faces()


class FaceRecognitionProcessor(VideoProcessorBase):
    """
    Streamlit WebRTC processor for live video face recognition with:
      - Active challenge-response liveness tracking (head yaw)
      - N-consecutive frame confirmation buffer
      - Class session awareness & late-arrival detection
    """

    def __init__(self):
        if not YUNET_PATH.exists():
            raise FileNotFoundError(f"YuNet model not found: {YUNET_PATH}")
        if not SFACE_PATH.exists():
            raise FileNotFoundError(f"SFace model not found: {SFACE_PATH}")

        self.detector = cv2.FaceDetectorYN_create(
            str(YUNET_PATH),
            "",
            (320, 320)
        )

        self.recognizer = cv2.FaceRecognizerSF_create(
            str(SFACE_PATH),
            ""
        )

        self.attendance_status = {}
        self.consecutive_matches = {}  # usn -> frame count
        self.liveness_session = LivenessSession(challenge_timeout=7.0)
        self.liveness_passed = False

    def recv(self, video_frame):
        # Convert incoming WebRTC frame to BGR format
        frame = video_frame.to_ndarray(format="bgr24")
        height, width = frame.shape[:2]

        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(frame)

        # Dynamic cache check: loads newly approved faces automatically
        current_embeddings, current_labels = get_known_faces()

        # Check if an active academic session exists
        active_session = get_active_session()

        # Draw Class Session Status Banner at top of video frame
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 36), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        if active_session:
            banner_text = f"CLASS ACTIVE: {active_session['subject_code']} ({active_session['subject_name']}) | Faculty: {active_session['faculty_name']}"
            banner_color = (0, 255, 128)  # Bright green
        else:
            banner_text = "MODE: GENERAL ATTENDANCE (No Subject Session Active)"
            banner_color = (0, 200, 255)  # Orange/amber

        cv2.putText(
            frame,
            banner_text,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            banner_color,
            2
        )

        if faces is not None and len(faces) > 0:
            # Process largest face
            face = max(faces, key=lambda f: f[2] * f[3])
            x, y, w, h = face[:4].astype(int)

            # Clamp coordinates
            x = max(0, x)
            y = max(0, y)
            w = min(width - x, w)
            h = min(height - y, h)

            if w > 10 and h > 10:
                face_roi = frame[y:y+h, x:x+w]
                landmarks = face[4:14]

                # 1. Active Challenge-Response Liveness Detection
                if not self.liveness_passed:
                    is_live, prompt_msg, prompt_color = self.liveness_session.update(landmarks, face_roi)
                    if is_live:
                        self.liveness_passed = True
                        box_color = (0, 255, 0)
                        display_text = "✓ Liveness Passed! Identifying..."
                    else:
                        box_color = prompt_color
                        display_text = prompt_msg
                else:
                    # 2. Face Feature Extraction & Recognition
                    aligned_face = self.recognizer.alignCrop(frame, face)
                    feature = self.recognizer.feature(aligned_face).flatten()
                    feature_norm = np.linalg.norm(feature)

                    if feature_norm != 0:
                        feature = feature / feature_norm

                        if len(current_embeddings) == 0:
                            box_color = (0, 165, 255)
                            display_text = "No Approved Faces"
                        else:
                            scores = np.dot(current_embeddings, feature)
                            best_index = int(np.argmax(scores))
                            best_score = float(scores[best_index])

                            if best_score >= THRESHOLD:
                                usn = str(current_labels[best_index])

                                # 3. N-Consecutive Frame Matching Requirement
                                current_count = self.consecutive_matches.get(usn, 0) + 1
                                self.consecutive_matches[usn] = current_count

                                if current_count < REQUIRED_CONSECUTIVE_FRAMES:
                                    box_color = (0, 255, 255)  # Cyan/Yellow verifying
                                    display_text = f"{usn} - Verifying [{current_count}/{REQUIRED_CONSECUTIVE_FRAMES}]"
                                else:
                                    box_color = (0, 255, 0)  # Green verified

                                    # Mark attendance once confirmed
                                    if usn not in self.attendance_status:
                                        result = mark_attendance(usn)
                                        if result:
                                            # Determine if marked Late or Present
                                            if active_session:
                                                try:
                                                    now = datetime.now()
                                                    sess_start = datetime.strptime(
                                                        f"{active_session['date']} {active_session['start_time']}",
                                                        "%Y-%m-%d %H:%M:%S"
                                                    )
                                                    elapsed_min = (now - sess_start).total_seconds() / 60.0
                                                    if elapsed_min > active_session["late_threshold_minutes"]:
                                                        self.attendance_status[usn] = f"Late ({active_session['subject_code']})"
                                                    else:
                                                        self.attendance_status[usn] = f"Present ({active_session['subject_code']})"
                                                except Exception:
                                                    self.attendance_status[usn] = f"Present ({active_session['subject_code']})"
                                            else:
                                                self.attendance_status[usn] = "Present"
                                        else:
                                            self.attendance_status[usn] = "Already Marked"

                                    status = self.attendance_status[usn]
                                    confidence_pct = int(best_score * 100)
                                    display_text = f"{usn} ({confidence_pct}%) - {status}"
                            else:
                                box_color = (0, 0, 255)  # Red unknown
                                display_text = f"Unknown ({int(best_score * 100)}%)"
                                self.consecutive_matches.clear()
                    else:
                        box_color = (0, 0, 255)
                        display_text = "Feature extraction failed"

                # Draw bounding box and display text
                cv2.rectangle(
                    frame,
                    (x, y),
                    (x + w, y + h),
                    box_color,
                    2
                )

                # Draw semi-transparent header bar for crisp text readability
                overlay_box = frame.copy()
                bar_y1 = max(38, y - 32)
                bar_y2 = max(38, y)
                cv2.rectangle(overlay_box, (x, bar_y1), (x + w + 140, bar_y2), (20, 20, 20), -1)
                cv2.addWeighted(overlay_box, 0.6, frame, 0.4, 0, frame)

                cv2.putText(
                    frame,
                    display_text,
                    (x + 4, max(y - 8, 26)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    box_color,
                    2
                )
        else:
            cv2.putText(
                frame,
                "Position face in camera view",
                (30, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 200, 255),
                2
            )

        from av import VideoFrame
        return VideoFrame.from_ndarray(frame, format="bgr24")
