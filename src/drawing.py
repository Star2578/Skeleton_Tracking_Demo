import cv2
import numpy as np
from src.pose_estimator import Pose, SKELETON_CONNECTIONS, KEYPOINT_NAMES
from src.analyzer import AnalysisResult

# ── Color palette (BGR) ──────────────────────────────────────────────────────
COLORS = [
    (0, 255, 128),   # green-cyan  – person 1
    (255, 128, 0),   # blue-orange – person 2
    (0, 180, 255),   # yellow      – person 3
    (180, 0, 255),   # magenta     – person 4
]
JOINT_COLOR = (255, 255, 255)
BOX_COLOR   = (60, 60, 255)


def get_color(track_id: int) -> tuple[int, int, int]:
    return COLORS[(max(track_id, 1) - 1) % len(COLORS)]


# ── Main draw call ────────────────────────────────────────────────────────────

def draw_frame(
    frame: np.ndarray,
    poses: list[Pose],
    analyses: list[AnalysisResult],
    draw_trajectory: bool = True,
    draw_angles: bool = True,
    draw_speed: bool = True,
) -> np.ndarray:
    out = frame.copy()
    analysis_map = {a.track_id: a for a in analyses}

    for pose in poses:
        tid = pose.track_id
        color = get_color(tid)
        analysis = analysis_map.get(tid)

        if draw_trajectory and analysis and len(analysis.trajectory) > 1:
            _draw_trajectory(out, analysis.trajectory, color)

        bbox = _bounding_box(pose)
        if bbox:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(out, (x1, y1), (x2, y2), BOX_COLOR, 2)
            _draw_label(out, f"ID: {tid}", (x1, y1 - 8), color)

        _draw_skeleton(out, pose, color)
        _draw_keypoints(out, pose)

        if bbox and analysis:
            _draw_info_overlay(out, analysis, bbox, color,
                               draw_angles, draw_speed)

    return out


# ── Sub-routines ──────────────────────────────────────────────────────────────

def _draw_skeleton(frame: np.ndarray, pose: Pose, color: tuple):
    px = pose.pixel_coords
    for a, b in SKELETON_CONNECTIONS:
        if a in px and b in px:
            cv2.line(frame, px[a], px[b], color, 2, cv2.LINE_AA)


def _draw_keypoints(frame: np.ndarray, pose: Pose):
    for idx, pt in pose.pixel_coords.items():
        cv2.circle(frame, pt, 5, JOINT_COLOR, -1, cv2.LINE_AA)
        cv2.circle(frame, pt, 5, (0, 0, 0), 1, cv2.LINE_AA)


def _draw_trajectory(frame: np.ndarray, trajectory: list, color: tuple):
    pts = np.array(trajectory, dtype=np.int32)
    for i in range(1, len(pts)):
        alpha = i / len(pts)
        c = tuple(int(v * alpha) for v in color)
        cv2.line(frame, tuple(pts[i - 1]), tuple(pts[i]), c, 2, cv2.LINE_AA)


def _bounding_box(pose: Pose):
    if not pose.pixel_coords:
        return None
    xs = [p[0] for p in pose.pixel_coords.values()]
    ys = [p[1] for p in pose.pixel_coords.values()]
    pad = 20
    return (max(0, min(xs) - pad), max(0, min(ys) - pad),
            max(xs) + pad, max(ys) + pad)


def _draw_label(frame: np.ndarray, text: str, pos: tuple, color: tuple):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 0.6, 2
    (tw, th), _ = cv2.getTextSize(text, font, scale, thick)
    x, y = pos
    cv2.rectangle(frame, (x, y - th - 4), (x + tw + 4, y + 2), (0, 0, 0), -1)
    cv2.putText(frame, text, (x + 2, y), font, scale, color, thick, cv2.LINE_AA)


def _draw_info_overlay(
    frame: np.ndarray,
    analysis: AnalysisResult,
    bbox: tuple,
    color: tuple,
    draw_angles: bool,
    draw_speed: bool,
):
    x1, y1, x2, y2 = bbox
    lines = []

    if draw_speed:
        speed_ms = analysis.speed_px_s / 200
        lines.append(("Speed", f"{speed_ms:.1f} m/s"))

    if draw_angles:
        for name, deg in analysis.angles.items():
            short = name.replace("Left ", "L ").replace("Right ", "R ")
            lines.append((short, f"{int(deg)} deg"))

    if not lines:
        return

    font  = cv2.FONT_HERSHEY_SIMPLEX
    pad   = 10
    row_h = 36
    box_w = 160
    box_h = len(lines) * row_h + pad * 2
    ox    = x2 + 10
    oy    = y1

    # Clamp to frame
    fh, fw = frame.shape[:2]
    if ox + box_w > fw:
        ox = x1 - box_w - 10
    if oy + box_h > fh:
        oy = fh - box_h - 4
    ox = max(ox, 0)
    oy = max(oy, 0)

    # Semi-transparent dark background
    overlay = frame.copy()
    cv2.rectangle(overlay, (ox, oy), (ox + box_w, oy + box_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Colored top accent + border
    cv2.rectangle(frame, (ox, oy), (ox + box_w, oy + 3), color, -1)
    cv2.rectangle(frame, (ox, oy), (ox + box_w, oy + box_h), color, 1)

    for i, (label, value) in enumerate(lines):
        row_y = oy + pad + i * row_h
        cv2.putText(frame, label,
                    (ox + 8, row_y + 13),
                    font, 0.40, (160, 160, 160), 1, cv2.LINE_AA)
        cv2.putText(frame, value,
                    (ox + 8, row_y + 30),
                    font, 0.60, color, 1, cv2.LINE_AA)
        if i < len(lines) - 1:
            dy = row_y + row_h
            cv2.line(frame, (ox + 6, dy), (ox + box_w - 6, dy), (50, 50, 50), 1)