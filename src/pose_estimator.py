import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from dataclasses import dataclass, field
from typing import Optional
import time


# MediaPipe keypoint indices we care about (matches the diagram)
KEYPOINT_NAMES = {
    0:  "Nose",
    11: "Left Shoulder",
    12: "Right Shoulder",
    13: "Left Elbow",
    14: "Right Elbow",
    15: "Left Wrist",
    16: "Right Wrist",
    23: "Left Hip",
    24: "Right Hip",
    25: "Left Knee",
    26: "Right Knee",
    27: "Left Ankle",
    28: "Right Ankle",
}

# Skeleton connections for drawing
SKELETON_CONNECTIONS = [
    (11, 12),  # shoulders
    (11, 13), (13, 15),  # left arm
    (12, 14), (14, 16),  # right arm
    (11, 23), (12, 24),  # torso sides
    (23, 24),             # hips
    (23, 25), (25, 27),  # left leg
    (24, 26), (26, 28),  # right leg
]


@dataclass
class Pose:
    """Detected pose for a single person in a single frame."""
    landmarks: dict[int, tuple[float, float, float]]  # idx -> (x_norm, y_norm, z_norm)
    pixel_coords: dict[int, tuple[int, int]]           # idx -> (px, py)
    confidence: float = 1.0
    track_id: int = -1


class PoseEstimator:
    """
    Wraps MediaPipe Pose Landmarker (task-based API).
    Supports both image and video modes.
    """

    def __init__(self, model_path: str, running_mode: str = "VIDEO", num_poses: int = 4):
        mode_map = {
            "IMAGE": mp_vision.RunningMode.IMAGE,
            "VIDEO": mp_vision.RunningMode.VIDEO,
        }
        running_mode_enum = mode_map.get(running_mode.upper(), mp_vision.RunningMode.VIDEO)

        base_options = mp_python.BaseOptions(model_asset_path=model_path)
        options = mp_vision.PoseLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode_enum,
            num_poses=num_poses,
            min_pose_detection_confidence=0.5,
            min_pose_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        self.running_mode = running_mode.upper()
        self._frame_ts_ms = 0

    def detect(self, frame_bgr: np.ndarray) -> list[Pose]:
        """
        Run pose detection on a BGR frame.
        Returns a list of Pose objects (one per detected person).
        """
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self.running_mode == "VIDEO":
            self._frame_ts_ms += 33  # ~30 fps assumption
            result = self.landmarker.detect_for_video(mp_image, self._frame_ts_ms)
        else:
            result = self.landmarker.detect(mp_image)

        poses = []
        if not result.pose_landmarks:
            return poses

        for person_landmarks in result.pose_landmarks:
            landmarks = {}
            pixel_coords = {}
            for idx in KEYPOINT_NAMES:
                if idx < len(person_landmarks):
                    lm = person_landmarks[idx]
                    landmarks[idx] = (lm.x, lm.y, lm.z)
                    pixel_coords[idx] = (int(lm.x * w), int(lm.y * h))
            poses.append(Pose(landmarks=landmarks, pixel_coords=pixel_coords))

        return poses

    def close(self):
        self.landmarker.close()