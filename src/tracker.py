import numpy as np
from collections import OrderedDict
from src.pose_estimator import Pose


class CentroidTracker:
    """
    Assigns stable integer track IDs to poses across frames.
    Uses the midpoint between left/right hips (or any available torso point)
    as the tracking centroid.
    """

    def __init__(self, max_disappeared: int = 30, max_distance: float = 150.0):
        self.next_id = 1
        self.tracks: OrderedDict[int, tuple[int, int]] = OrderedDict()  # id -> centroid
        self.disappeared: OrderedDict[int, int] = OrderedDict()          # id -> frames_missing
        self.max_disappeared = max_disappeared
        self.max_distance = max_distance

    def _centroid(self, pose: Pose) -> tuple[int, int]:
        """Pick best representative centroid from pose landmarks."""
        px = pose.pixel_coords
        # Try hip midpoint first
        if 23 in px and 24 in px:
            x = (px[23][0] + px[24][0]) // 2
            y = (px[23][1] + px[24][1]) // 2
            return (x, y)
        # Fall back to shoulder midpoint
        if 11 in px and 12 in px:
            x = (px[11][0] + px[12][0]) // 2
            y = (px[11][1] + px[12][1]) // 2
            return (x, y)
        # Fall back to nose
        if 0 in px:
            return px[0]
        # Last resort: first available keypoint
        return list(px.values())[0]

    def update(self, poses: list[Pose]) -> list[Pose]:
        """
        Match new poses to existing tracks.
        Updates track IDs on the Pose objects in-place and returns them.
        """
        new_centroids = [self._centroid(p) for p in poses]

        # No existing tracks → register all as new
        if len(self.tracks) == 0:
            for i, pose in enumerate(poses):
                self._register(pose, new_centroids[i])
            return poses

        # No new detections → mark all existing as disappeared
        if len(poses) == 0:
            for tid in list(self.disappeared):
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self._deregister(tid)
            return poses

        # Build distance matrix: existing_tracks × new_detections
        existing_ids = list(self.tracks.keys())
        existing_centroids = [self.tracks[tid] for tid in existing_ids]

        D = np.zeros((len(existing_ids), len(new_centroids)), dtype=float)
        for r, ec in enumerate(existing_centroids):
            for c, nc in enumerate(new_centroids):
                D[r, c] = np.linalg.norm(np.array(ec) - np.array(nc))

        # Greedy matching: sort rows by min col value
        rows = D.min(axis=1).argsort()
        used_rows, used_cols = set(), set()

        for row in rows:
            col = D[row].argmin()
            if row in used_rows or col in used_cols:
                continue
            if D[row, col] > self.max_distance:
                continue
            tid = existing_ids[row]
            self.tracks[tid] = new_centroids[col]
            self.disappeared[tid] = 0
            poses[col].track_id = tid
            used_rows.add(row)
            used_cols.add(col)

        # Unmatched existing → increment disappeared
        for row in range(len(existing_ids)):
            if row not in used_rows:
                tid = existing_ids[row]
                self.disappeared[tid] += 1
                if self.disappeared[tid] > self.max_disappeared:
                    self._deregister(tid)

        # Unmatched new detections → register as new
        for col in range(len(poses)):
            if col not in used_cols:
                self._register(poses[col], new_centroids[col])

        return poses

    def _register(self, pose: Pose, centroid: tuple[int, int]):
        tid = self.next_id
        self.tracks[tid] = centroid
        self.disappeared[tid] = 0
        pose.track_id = tid
        self.next_id += 1

    def _deregister(self, tid: int):
        del self.tracks[tid]
        del self.disappeared[tid]

    def reset(self):
        self.tracks.clear()
        self.disappeared.clear()
        self.next_id = 1