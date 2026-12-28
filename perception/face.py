"""Face detection, landmarks, head pose and eye/mouth metrics.

Uses MediaPipe FaceMesh (legacy solutions). The model ships inside the
mediapipe wheel, so no runtime download is required.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# --- FaceMesh landmark indices ---
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
LEFT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_LEFT, MOUTH_RIGHT = 61, 291
MOUTH_TOP, MOUTH_BOTTOM = 13, 14

NOSE_TIP = 1
CHIN = 152
RIGHT_EYE_OUTER = 33
LEFT_EYE_OUTER = 263
RIGHT_MOUTH = 61
LEFT_MOUTH = 291

FOREHEAD_TOP = 10
BROW_CENTER = 151
FOREHEAD_LEFT = 127
FOREHEAD_RIGHT = 356
RIGHT_EAR = 234
LEFT_EAR = 454

IMAGE_IDS = [NOSE_TIP, CHIN, RIGHT_EYE_OUTER, LEFT_EYE_OUTER, RIGHT_MOUTH, LEFT_MOUTH]

# Generic 3D face model points (mm), used with solvePnP.
MODEL_POINTS = np.array(
    [
        (0.0, 0.0, 0.0),          # nose tip
        (0.0, -63.6, -12.5),      # chin
        (-43.3, 32.7, -26.0),     # right eye outer
        (43.3, 32.7, -26.0),      # left eye outer
        (-28.9, -28.9, -24.1),    # right mouth corner
        (28.9, -28.9, -24.1),     # left mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class FaceResult:
    detected: bool = False
    landmarks: Optional[np.ndarray] = None
    bbox: Optional[Tuple[int, int, int, int]] = None
    ear: float = 0.0
    ear_left: float = 0.0
    ear_right: float = 0.0
    mar: float = 0.0
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    gaze_zone: str = "unknown"
    # Baseline-corrected iris offset in units of eye width.
    # Positive gaze_dx = driver's own left glance; positive gaze_dy = downward.
    gaze_dx: float = 0.0
    gaze_dy: float = 0.0
    face_width: float = 1.0
    centroid: Optional[np.ndarray] = None
    head_delta: float = 0.0
    face_shift: float = 0.0
    eye_closed: bool = False


class FaceAnalyzer:
    def __init__(self, driver_lock=None) -> None:
        self.driver_lock = driver_lock
        self.face_mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2 if driver_lock else 1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.prev_raw_pose: Optional[Tuple[float, float, float]] = None
        self.prev_centroid: Optional[np.ndarray] = None
        self.ema_ear: Optional[float] = None
        self.ema_mar: Optional[float] = None
        # Startup pose calibration removes the model's constant pitch/yaw offset.
        self.pose_calibrating = True
        self.pose_calib_frames = 90  # ~3 s at 30 fps
        self.pose_calib = []
        self.gaze_calib = []
        self.gaze_baseline: Optional[Tuple[float, float]] = None
        self.pose_baseline: Optional[Tuple[float, float, float]] = None

    # ---- public API ----
    def process(self, frame_bgr: np.ndarray, t=0.) -> FaceResult:
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.face_mesh.process(rgb)

        candidates = [np.array([(p.x * w, p.y * h) for p in mesh.landmark], dtype=np.float32)
                      for mesh in result.multi_face_landmarks or []]
        lm = (self.driver_lock.select(frame_bgr, candidates, t) if self.driver_lock
              else candidates[0] if candidates else None)
        if lm is None:
            self.prev_raw_pose = None
            self.prev_centroid = None
            self.ema_ear = self.ema_mar = None
            return FaceResult(detected=False)

        x1, y1 = lm.min(axis=0)
        x2, y2 = lm.max(axis=0)
        bbox = (
            int(max(0, x1)),
            int(max(0, y1)),
            int(min(w - 1, x2)),
            int(min(h - 1, y2)),
        )

        ear_right = self._eye_ear(lm, RIGHT_EYE)
        ear_left = self._eye_ear(lm, LEFT_EYE)
        ear = (ear_right + ear_left) / 2.0
        mar = self._mouth_ratio(lm)

        # Light EMA smoothing for display / threshold stability.
        self.ema_ear = ear if self.ema_ear is None else 0.6 * self.ema_ear + 0.4 * ear
        self.ema_mar = mar if self.ema_mar is None else 0.6 * self.ema_mar + 0.4 * mar
        ear_s, mar_s = self.ema_ear, self.ema_mar

        yaw_raw, pitch_raw, roll_raw = self._head_pose(lm)
        dx_raw, dy_raw = self._iris_offset(lm)

        if self.pose_calibrating:
            self.pose_calib.append((yaw_raw, pitch_raw, roll_raw))
            self.gaze_calib.append((dx_raw, dy_raw))
            if len(self.pose_calib) >= self.pose_calib_frames:
                arr = np.asarray(self.pose_calib, dtype=np.float32)
                self.pose_baseline = tuple(
                    float(v) for v in np.median(arr, axis=0)
                )
                garr = np.asarray(self.gaze_calib, dtype=np.float32)
                self.gaze_baseline = tuple(float(v) for v in np.median(garr, axis=0))
                self.pose_calibrating = False
                print(
                    "[calibration] head pose baseline "
                    f"yaw={self.pose_baseline[0]:.1f} "
                    f"pitch={self.pose_baseline[1]:.1f} "
                    f"roll={self.pose_baseline[2]:.1f}"
                )

        if self.pose_baseline is not None:
            by, bp, br = self.pose_baseline
            yaw, pitch, roll = yaw_raw - by, pitch_raw - bp, roll_raw - br
        else:
            yaw, pitch, roll = yaw_raw, pitch_raw, roll_raw

        face_width = float(np.linalg.norm(lm[LEFT_EAR] - lm[RIGHT_EAR]))
        if face_width < 1.0:
            face_width = float(max(1, bbox[2] - bbox[0]))

        centroid = lm[[NOSE_TIP, RIGHT_EYE_OUTER, LEFT_EYE_OUTER, RIGHT_MOUTH, LEFT_MOUTH]].mean(
            axis=0
        )

        head_delta = 0.0
        # A new calibration origin must not look like physical motion.
        if self.prev_raw_pose is not None:
            py, pp, pr = self.prev_raw_pose
            head_delta = (abs(yaw_raw - py) + abs(pitch_raw - pp) + abs(roll_raw - pr)) / 3.0

        face_shift = 0.0
        if self.prev_centroid is not None:
            face_shift = float(np.linalg.norm(centroid - self.prev_centroid) / face_width)

        self.prev_raw_pose = (yaw_raw, pitch_raw, roll_raw)
        self.prev_centroid = centroid

        if self.gaze_baseline is not None:
            gaze_dx = float(dx_raw - self.gaze_baseline[0])
            gaze_dy = float(dy_raw - self.gaze_baseline[1])
        else:
            gaze_dx = gaze_dy = 0.0

        return FaceResult(
            detected=True,
            landmarks=lm,
            bbox=bbox,
            ear=float(ear_s),
            ear_left=float(ear_left),
            ear_right=float(ear_right),
            mar=float(mar_s),
            yaw=float(yaw),
            pitch=float(pitch),
            roll=float(roll),
            gaze_zone=self._gaze_zone(lm, yaw, pitch, gaze_dx, gaze_dy),
            gaze_dx=gaze_dx,
            gaze_dy=gaze_dy,
            face_width=face_width,
            centroid=centroid,
            head_delta=float(head_delta),
            face_shift=float(face_shift),
            eye_closed=bool(ear_s < 0.18),
        )

    def close(self) -> None:
        self.face_mesh.close()

    # ---- helpers ----
    @staticmethod
    def _eye_ear(lm: np.ndarray, idx) -> float:
        p1, p2, p3, p4, p5, p6 = lm[idx]
        v1 = float(np.linalg.norm(p2 - p6))
        v2 = float(np.linalg.norm(p3 - p5))
        hdist = float(np.linalg.norm(p1 - p4))
        return (v1 + v2) / (2.0 * hdist + 1e-6)

    @staticmethod
    def _mouth_ratio(lm: np.ndarray) -> float:
        vertical = float(np.linalg.norm(lm[MOUTH_TOP] - lm[MOUTH_BOTTOM]))
        horizontal = float(np.linalg.norm(lm[MOUTH_LEFT] - lm[MOUTH_RIGHT]))
        return vertical / (horizontal + 1e-6)

    @staticmethod
    def _head_pose(lm: np.ndarray) -> Tuple[float, float, float]:
        """Landmark geometry head pose.

        solvePnP with a generic 3D face model is sensitive to the model's
        y-up / z-back convention and produced a 180-degree ambiguity. For a
        DMS demo, nose-vs-eye geometry is more stable and much easier to
        calibrate: the constant offsets are removed by startup calibration.
        """
        right_eye = (lm[RIGHT_EYE_OUTER] + lm[133]) / 2.0
        left_eye = (lm[LEFT_EYE_OUTER] + lm[362]) / 2.0
        eye_mid = (right_eye + left_eye) / 2.0
        iod = float(np.linalg.norm(left_eye - right_eye))
        if iod < 1e-3:
            return 0.0, 0.0, 0.0

        nose = lm[NOSE_TIP]
        yaw = math.degrees(math.atan2(float(nose[0] - eye_mid[0]), iod))
        pitch = math.degrees(math.atan2(float(nose[1] - eye_mid[1]), iod))
        roll = math.degrees(
            math.atan2(
                float(left_eye[1] - right_eye[1]),
                float(left_eye[0] - right_eye[0]),
            )
        )
        return yaw, pitch, roll

    def reset_calibration(self) -> None:
        self.pose_calibrating = True
        self.pose_calib = []
        self.pose_baseline = None
        self.gaze_calib = []
        self.gaze_baseline = None

    @staticmethod
    def _iris_offset(lm: np.ndarray) -> Tuple[float, float]:
        """Iris offset relative to eye-corner midpoint, in units of eye width."""
        if lm is None or lm.shape[0] < 478:
            return 0.0, 0.0
        right_iris = lm[468:473].mean(axis=0)
        left_iris = lm[473:478].mean(axis=0)
        right_center = (lm[RIGHT_EYE_OUTER] + lm[133]) / 2.0
        left_center = (lm[LEFT_EYE_OUTER] + lm[362]) / 2.0
        right_w = max(float(np.linalg.norm(lm[RIGHT_EYE_OUTER] - lm[133])), 1e-3)
        left_w = max(float(np.linalg.norm(lm[LEFT_EYE_OUTER] - lm[362])), 1e-3)
        dx = (
            (right_iris[0] - right_center[0]) / right_w
            + (left_iris[0] - left_center[0]) / left_w
        ) / 2.0
        dy = (
            (right_iris[1] - right_center[1]) / right_w
            + (left_iris[1] - left_center[1]) / left_w
        ) / 2.0
        return float(dx), float(dy)

    @staticmethod
    def _gaze_zone(
        lm: np.ndarray,
        yaw: float,
        pitch: float,
        gaze_dx: Optional[float] = None,
        gaze_dy: Optional[float] = None,
    ) -> str:
        # Left/right follow the DRIVER'S OWN body direction:
        # landmark 263 (driver's left eye) sits at larger image x, so nose/iris
        # moving toward +x (positive yaw / positive dx) means driver looks LEFT.
        if gaze_dx is None or gaze_dy is None:
            gaze_dx, gaze_dy = FaceAnalyzer._iris_offset(lm)
        score_y = 0.50 * (pitch / 35.0) + 1.2 * gaze_dy
        if score_y > 0.50:
            return "down"
        if lm is None or lm.shape[0] < 478:
            if yaw > 20:
                return "left"
            if yaw < -20:
                return "right"
            return "front"

        score_left = 0.50 * (yaw / 25.0) + 2.5 * gaze_dx
        if score_left > 0.32:
            return "left"
        if score_left < -0.32:
            return "right"
        return "front"
