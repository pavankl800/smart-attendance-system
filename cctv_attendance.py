"""
cctv_attendance.py
Autonomous Classroom CCTV Face Recognition Attendance System.

Key Engineering Features:
  1. Threaded RTSP/IP Stream Grabber: Prevents OpenCV queue lag and buffer bloat.
  2. Multi-Face Concurrent Processing: Scans all students in the classroom concurrently.
  3. Dynamic Multi-Scale YuNet Face Detector: High resolution input for distant/seated faces.
  4. SFace 128-d Metric Embedding Matching against approved student database.
  5. Spatio-Temporal Multi-Frame Voting: Requires N confirmed detections before DB write.
  6. Academic Session Integration: Automatically marks Present / Late for active timetable session.
  7. Dual-Mode Execution: Works as a standalone CLI daemon or imported into Streamlit dashboard.
"""

import cv2
import numpy as np
import threading
import time
import logging
import argparse
from datetime import datetime
from pathlib import Path

from database import mark_attendance, get_active_session, BASE_DIR
from recognize_face import get_known_faces, THRESHOLD

# Configure Logging
logger = logging.getLogger("SmartAttendance.CCTV")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] [CCTV] %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(sh)

# Model Paths
MODEL_DIR = BASE_DIR / "models"
YUNET_PATH = MODEL_DIR / "face_detection_yunet_2023mar.onnx"
SFACE_PATH = MODEL_DIR / "face_recognition_sface_2021dec.onnx"

# CCTV Defaults
DEFAULT_INPUT_SIZE = (640, 640)
DEFAULT_MIN_FACE_SIZE = 28
DEFAULT_REQUIRED_FRAMES = 5


class RTSPStreamReader:
    """
    Threaded VideoCapture wrapper. Continuously grabs frames in a background
    thread so the main recognition thread always gets the freshest live frame
    with near-zero RTSP buffer delay.
    """
    def __init__(self, src):
        # Handle numeric camera index string e.g. "0"
        if isinstance(src, str) and src.isdigit():
            src = int(src)
        self.src = src
        self.cap = cv2.VideoCapture(self.src)
        self.status = False
        self.frame = None
        self.stopped = False
        self.lock = threading.Lock()

        if self.cap.isOpened():
            self.status, self.frame = self.cap.read()
            self.thread = threading.Thread(target=self._worker, daemon=True)
            self.thread.start()
            logger.info(f"Stream reader started successfully for: {self.src}")
        else:
            logger.warning(f"Could not open stream: {self.src}")

    def _worker(self):
        while not self.stopped:
            if not self.cap.isOpened():
                time.sleep(0.5)
                continue

            grabbed = self.cap.grab()
            if grabbed:
                ret, frame = self.cap.retrieve()
                with self.lock:
                    self.status = ret
                    self.frame = frame
            else:
                time.sleep(0.01)

    def read(self):
        with self.lock:
            if self.frame is not None:
                return self.status, self.frame.copy()
            return self.status, None

    def release(self):
        self.stopped = True
        if self.cap.isOpened():
            self.cap.release()
        logger.info("Stream reader released.")


class ClassroomCCTVEngine:
    """
    High-capacity Multi-Face Detection and Recognition Engine for classroom CCTV streams.
    """
    def __init__(
        self,
        input_size=DEFAULT_INPUT_SIZE,
        min_face_size=DEFAULT_MIN_FACE_SIZE,
        required_consecutive_frames=DEFAULT_REQUIRED_FRAMES,
        score_threshold=0.6,
        cosine_threshold=THRESHOLD
    ):
        if not YUNET_PATH.exists():
            raise FileNotFoundError(f"YuNet model missing: {YUNET_PATH}")
        if not SFACE_PATH.exists():
            raise FileNotFoundError(f"SFace model missing: {SFACE_PATH}")

        self.input_size = input_size
        self.min_face_size = min_face_size
        self.required_frames = required_consecutive_frames
        self.cosine_threshold = cosine_threshold

        self.detector = cv2.FaceDetectorYN_create(
            str(YUNET_PATH),
            "",
            self.input_size,
            score_threshold=score_threshold,
            nms_threshold=0.3
        )
        self.recognizer = cv2.FaceRecognizerSF_create(
            str(SFACE_PATH),
            ""
        )

        # Buffers for temporal smoothing
        self.consecutive_matches = {}   # usn -> frame count
        self.session_marked = {}        # usn -> status string
        self.last_seen_timestamp = {}   # usn -> timestamp

    def process_frame(self, frame):
        """
        Process a single BGR video frame from classroom CCTV.
        Detects ALL faces, aligns, matches against approved embeddings,
        draws HUD & bounding boxes, and marks attendance.

        Returns:
            annotated_frame: np.ndarray (BGR)
            detections_summary: list of dicts describing detected students
        """
        if frame is None:
            return None, []

        h, w = frame.shape[:2]
        self.detector.setInputSize((w, h))

        # Dynamically reload embeddings if new students approved
        known_embeddings, known_labels = get_known_faces()
        active_session = get_active_session()

        # Execute YuNet multi-face detection
        _, faces = self.detector.detect(frame)

        annotated = frame.copy()
        detections_summary = []

        # Draw Class Session Status Banner at top
        overlay_banner = annotated.copy()
        cv2.rectangle(overlay_banner, (0, 0), (w, 42), (18, 18, 18), -1)
        cv2.addWeighted(overlay_banner, 0.75, annotated, 0.25, 0, annotated)

        if active_session:
            banner_text = f"CCTV CLASSROOM: {active_session['subject_code']} - {active_session['subject_name']} | Faculty: {active_session['faculty_name']}"
            banner_color = (0, 255, 128)
        else:
            banner_text = "CCTV CLASSROOM: General Attendance Mode (No Active Subject Session)"
            banner_color = (0, 200, 255)

        cv2.putText(
            annotated,
            banner_text,
            (14, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            banner_color,
            2
        )

        detected_count = len(faces) if (faces is not None and len(faces) > 0) else 0

        # Sub-status indicator
        sub_text = f"Detected Faces: {detected_count} | Registered Database: {len(known_labels)}"
        cv2.putText(
            annotated,
            sub_text,
            (w - 380, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1
        )

        if faces is not None and len(faces) > 0:
            for face in faces:
                x, y, fw, fh = face[:4].astype(int)

                # Clamp coordinates to frame boundaries
                x = max(0, x)
                y = max(0, y)
                fw = min(w - x, fw)
                fh = min(h - y, fh)

                # Filter out distant background noise / sub-threshold crops
                if fw < self.min_face_size or fh < self.min_face_size:
                    continue

                aligned_face = self.recognizer.alignCrop(frame, face)
                feature = self.recognizer.feature(aligned_face).flatten()
                feature_norm = np.linalg.norm(feature)

                if feature_norm == 0 or len(known_embeddings) == 0:
                    box_color = (0, 0, 255)
                    display_text = "Unknown"
                    tag_status = "Unknown"
                    usn_identified = None
                    conf = 0.0
                else:
                    feature = feature / feature_norm
                    scores = np.dot(known_embeddings, feature)
                    best_index = int(np.argmax(scores))
                    best_score = float(scores[best_index])
                    conf = best_score

                    if best_score >= self.cosine_threshold:
                        usn = str(known_labels[best_index])
                        usn_identified = usn

                        # Update temporal confirmation buffer
                        count = self.consecutive_matches.get(usn, 0) + 1
                        self.consecutive_matches[usn] = count
                        self.last_seen_timestamp[usn] = time.time()

                        if count < self.required_frames:
                            box_color = (0, 255, 255)  # Yellow verifying
                            display_text = f"{usn} [Verifying {count}/{self.required_frames}]"
                            tag_status = "Verifying"
                        else:
                            # Confirmed identity across temporal window
                            box_color = (0, 255, 0)  # Green verified

                            if usn not in self.session_marked:
                                result = mark_attendance(usn)
                                if result:
                                    if active_session:
                                        try:
                                            now = datetime.now()
                                            start = datetime.strptime(
                                                f"{active_session['date']} {active_session['start_time']}",
                                                "%Y-%m-%d %H:%M:%S"
                                            )
                                            elapsed = (now - start).total_seconds() / 60.0
                                            if elapsed > active_session["late_threshold_minutes"]:
                                                self.session_marked[usn] = "Late"
                                            else:
                                                self.session_marked[usn] = "Present"
                                        except Exception:
                                            self.session_marked[usn] = "Present"
                                    else:
                                        self.session_marked[usn] = "Present"
                                    logger.info(f"Marked {usn} as {self.session_marked[usn]}")
                                else:
                                    self.session_marked[usn] = "Already Marked"

                            status_str = self.session_marked.get(usn, "Present")
                            display_text = f"{usn} [{status_str}] ({int(best_score * 100)}%)"
                            tag_status = status_str
                    else:
                        box_color = (0, 0, 255)
                        display_text = f"Unknown ({int(best_score * 100)}%)"
                        tag_status = "Unknown"
                        usn_identified = None

                # Render Bounding Box
                cv2.rectangle(annotated, (x, y), (x + fw, y + fh), box_color, 2)

                # Render Name Plate Tag
                tag_bg = annotated.copy()
                ty1 = max(42, y - 24)
                ty2 = max(42, y)
                cv2.rectangle(tag_bg, (x, ty1), (x + max(120, int(fw * 1.3)), ty2), (25, 25, 25), -1)
                cv2.addWeighted(tag_bg, 0.65, annotated, 0.35, 0, annotated)

                cv2.putText(
                    annotated,
                    display_text,
                    (x + 4, max(y - 6, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.48,
                    box_color,
                    2
                )

                detections_summary.append({
                    "usn": usn_identified,
                    "confidence": conf,
                    "status": tag_status,
                    "box": (x, y, fw, fh)
                })

        return annotated, detections_summary


def run_cctv_daemon(source=0, display=True, frame_skip=2):
    """
    Continuous standalone CCTV attendance daemon.
    """
    logger.info(f"Initiating Classroom CCTV Attendance Daemon on stream source: {source}")
    reader = RTSPStreamReader(source)
    engine = ClassroomCCTVEngine()

    frame_count = 0
    fps_time = time.time()
    fps = 0.0

    try:
        while True:
            ret, frame = reader.read()
            if not ret or frame is None:
                time.sleep(0.04)
                continue

            frame_count += 1
            if frame_count % frame_skip != 0:
                continue

            annotated_frame, summary = engine.process_frame(frame)

            # Calculate FPS
            now = time.time()
            if now - fps_time >= 1.0:
                fps = frame_count / (now - fps_time)
                frame_count = 0
                fps_time = now

            cv2.putText(
                annotated_frame,
                f"FPS: {fps:.1f}",
                (14, annotated_frame.shape[0] - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 255),
                2
            )

            if display:
                cv2.imshow("Classroom CCTV Smart Attendance (Press 'q' to Exit)", annotated_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("Termination signal 'q' received. Exiting.")
                    break
    except KeyboardInterrupt:
        logger.info("Keyboard interrupt received.")
    finally:
        reader.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Smart Attendance Classroom CCTV Daemon")
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera source: integer index (e.g. 0), RTSP URL (e.g. rtsp://...), HTTP stream, or MP4 video file path"
    )
    parser.add_argument("--no-display", action="store_true", help="Run in headless background mode without GUI window")
    parser.add_argument("--frame-skip", type=int, default=2, help="Process every Nth frame to balance CPU utilization")

    args = parser.parse_args()
    run_cctv_daemon(source=args.source, display=not args.no_display, frame_skip=args.frame_skip)
