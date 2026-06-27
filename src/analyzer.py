import numpy as np
import math
from collections import deque
from dataclasses import dataclass, field
from src.pose_estimator import Pose


# ── Joint angle definitions ──────────────────────────────────────────────────
# Each entry: (joint_name, point_A, vertex, point_B)
JOINT_ANGLES = {
    "Left Knee":   (25, 23, 27),   # hip → knee → ankle
    "Right Knee":  (26, 24, 28),
    "Left Elbow":  (11, 13, 15),   # shoulder → elbow → wrist
    "Right Elbow": (12, 14, 16),
    "Left Hip":    (11, 23, 25),   # shoulder → hip → knee
    "Right Hip":   (12, 24, 26),
}

# ── Per-track state ───────────────────────────────────────────────────────────
@dataclass
class TrackState:
    history: deque = field(default_factory=lambda: deque(maxlen=60))  # (cx, cy) centroid history
    prev_centroid: tuple | None = None
    speed_px_s: float = 0.0
    trajectory: deque = field(default_factory=lambda: deque(maxlen=90))


@dataclass
class AnalysisResult:
    track_id: int
    angles: dict[str, float]          # joint name → degrees
    speed_px_s: float
    trajectory: list[tuple[int, int]]


class Analyzer:
    """
    Stateful analyzer; call update() every frame with the list of tracked poses.
    """

    def __init__(self, fps: float = 30.0):
        self.fps = fps
        self._states: dict[int, TrackState] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def update(self, poses: list[Pose]) -> list[AnalysisResult]:
        results = []
        active_ids = set()

        for pose in poses:
            tid = pose.track_id
            if tid < 0:
                continue
            active_ids.add(tid)

            if tid not in self._states:
                self._states[tid] = TrackState()

            state = self._states[tid]
            px = pose.pixel_coords

            # Centroid
            cx, cy = self._centroid(px)
            state.trajectory.append((cx, cy))

            # Speed
            if state.prev_centroid is not None:
                dist = math.hypot(cx - state.prev_centroid[0], cy - state.prev_centroid[1])
                state.speed_px_s = dist * self.fps
            state.prev_centroid = (cx, cy)

            # Angles
            angles = {}
            for name, (a, v, b) in JOINT_ANGLES.items():
                if a in px and v in px and b in px:
                    angles[name] = self._angle(px[a], px[v], px[b])

            results.append(AnalysisResult(
                track_id=tid,
                angles=angles,
                speed_px_s=state.speed_px_s,
                trajectory=list(state.trajectory),
            ))

        # Clean up stale tracks
        for tid in list(self._states):
            if tid not in active_ids:
                del self._states[tid]

        return results

    def reset(self):
        self._states.clear()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _centroid(px: dict[int, tuple[int, int]]) -> tuple[int, int]:
        if 23 in px and 24 in px:
            return ((px[23][0] + px[24][0]) // 2, (px[23][1] + px[24][1]) // 2)
        vals = list(px.values())
        return (int(np.mean([v[0] for v in vals])), int(np.mean([v[1] for v in vals])))

    @staticmethod
    def _angle(a: tuple[int, int], v: tuple[int, int], b: tuple[int, int]) -> float:
        """Angle at vertex v in the triangle a-v-b, in degrees."""
        va = np.array(a) - np.array(v)
        vb = np.array(b) - np.array(v)
        cos_angle = np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb) + 1e-6)
        return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))