"""
Real-time Anti-Spoofing and Liveness Detection Module.
Uses YuNet 5-point facial landmarks to calculate head yaw/pose ratio
and enforces active challenge-response ("Look Center" -> "Turn Left/Right")
alongside passive frequency/texture analysis to prevent photo and video replay attacks.
"""

import cv2
import numpy as np
import time
import random
import logging

logger = logging.getLogger("SmartAttendance.Liveness")


def calculate_head_yaw(face_landmarks: np.ndarray) -> tuple[str, float]:
    """
    Calculate head pose/yaw direction from YuNet's 5 facial landmarks:
      landmarks[0:2] = Right Eye (subject's right, observer's left)
      landmarks[2:4] = Left Eye (subject's left, observer's right)
      landmarks[4:6] = Nose tip
      landmarks[6:8] = Right mouth corner
      landmarks[8:10] = Left mouth corner
    Returns: (direction_str: 'CENTER'|'TURN_LEFT'|'TURN_RIGHT', yaw_ratio: float)
    """
    try:
        rx, ry = face_landmarks[0], face_landmarks[1]
        lx, ly = face_landmarks[2], face_landmarks[3]
        nx, ny = face_landmarks[4], face_landmarks[5]

        # Horizontal distances from nose to each eye
        dist_right_eye = abs(nx - rx)
        dist_left_eye = abs(lx - nx)

        yaw_ratio = dist_right_eye / (dist_left_eye + 1e-6)

        if 0.70 <= yaw_ratio <= 1.40:
            direction = "CENTER"
        elif yaw_ratio > 1.60:
            # Nose shifted towards left eye (subject turning to their left)
            direction = "TURN_LEFT"
        elif yaw_ratio < 0.60:
            # Nose shifted towards right eye (subject turning to their right)
            direction = "TURN_RIGHT"
        else:
            direction = "SLIGHT_TURN"

        return direction, round(float(yaw_ratio), 2)
    except Exception as e:
        logger.error(f"Error calculating head yaw: {e}")
        return "UNKNOWN", 1.0


def check_passive_anti_spoof(face_roi: np.ndarray) -> tuple[bool, str]:
    """
    Passive anti-spoofing heuristic:
    Checks for flat printouts, paper textures, or heavy moiré screen artifacts
    using Laplacian variance and color-space chroma diversity.
    """
    if face_roi is None or face_roi.size == 0:
        return False, "Empty face region"

    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Extremely low texture variance indicates a printed photo held far away or out-of-focus phone screen
    if lap_var < 35.0:
        return False, f"Passive Spoof Alert: Low texture variance ({lap_var:.1f})"

    # High saturation specular glare check (phone screen flashlight reflection)
    hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
    v_channel = hsv[:, :, 2]
    glare_ratio = np.count_nonzero(v_channel > 250) / (face_roi.shape[0] * face_roi.shape[1] + 1e-6)

    if glare_ratio > 0.18:
        return False, f"Passive Spoof Alert: Screen glare detected ({glare_ratio*100:.1f}%)"

    return True, "Passive check passed"


class LivenessSession:
    """
    Interactive Challenge-Response Liveness Session:
    1. Prompts candidate to: Look Center -> Turn Left (or Turn Right)
    2. Once candidate performs the movement within the challenge window: Liveness Verified!
    """

    def __init__(self, challenge_timeout: float = 6.0):
        self.timeout = challenge_timeout
        self.challenges = ["TURN_LEFT", "TURN_RIGHT"]
        self.reset()

    def reset(self):
        """Reset state machine for a new verification session."""
        self.target_turn = random.choice(self.challenges)
        self.state = "WAITING_CENTER"  # WAITING_CENTER -> WAITING_TURN -> VERIFIED
        self.start_time = time.time()
        self.center_confirmed_time = None
        self.verified = False
        self.feedback_message = "Please look directly at camera"

    def update(self, face_landmarks: np.ndarray, face_roi: np.ndarray) -> tuple[bool, str, tuple]:
        """
        Update state machine with landmarks from the current video frame.
        Returns: (is_verified: bool, display_prompt: str, color_bgr: tuple)
        """
        now = time.time()
        direction, ratio = calculate_head_yaw(face_landmarks)

        # Timeout check
        if now - self.start_time > self.timeout and not self.verified:
            self.reset()
            return False, "Challenge timed out. Restarting...", (0, 165, 255)

        # 1. State 1: Look straight ahead (Center)
        if self.state == "WAITING_CENTER":
            if direction == "CENTER":
                self.state = "WAITING_TURN"
                self.center_confirmed_time = now
                target_label = "TURN HEAD LEFT" if self.target_turn == "TURN_LEFT" else "TURN HEAD RIGHT"
                self.feedback_message = f"Challenge: {target_label}"
                return False, self.feedback_message, (0, 255, 255)
            else:
                return False, "Step 1: Look directly at camera", (0, 255, 255)

        # 2. State 2: Execute Head Turn Challenge
        elif self.state == "WAITING_TURN":
            target_label = "TURN HEAD LEFT" if self.target_turn == "TURN_LEFT" else "TURN HEAD RIGHT"

            if direction == self.target_turn:
                # Passive check confirmation
                passive_ok, passive_msg = check_passive_anti_spoof(face_roi)
                if not passive_ok:
                    self.reset()
                    return False, f"Anti-spoof rejected: {passive_msg}", (0, 0, 255)

                self.state = "VERIFIED"
                self.verified = True
                self.feedback_message = "✓ Liveness Verified!"
                return True, self.feedback_message, (0, 255, 0)
            else:
                elapsed = int(self.timeout - (now - self.start_time))
                return False, f"{target_label} ({elapsed}s)", (0, 255, 255)

        # 3. State 3: Already Verified
        elif self.state == "VERIFIED":
            return True, "✓ Liveness Verified!", (0, 255, 0)

        return False, "Verifying liveness...", (0, 255, 255)
