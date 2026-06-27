import cv2
import numpy as np
import argparse
import time
from pathlib import Path

from src.pose_estimator import PoseEstimator
from src.tracker import CentroidTracker
from src.analyzer import Analyzer, JOINT_ANGLES
from src.drawing import draw_frame

MODEL_PATH  = "models/pose_landmarker_full.task"
DEFAULT_FPS = 30.0
WIN_NAME    = "Skeleton Tracking"

KEYS = {
    ord('t'): 'draw_trajectory',
    ord('a'): 'draw_angles',
    ord('s'): 'draw_speed',
    ord('q'): 'quit',
    27:        'quit',   # ESC
}


def draw_hud(frame: np.ndarray, flags: dict, fps: float, n_people: int):
    """Top-left HUD: FPS, people count, toggle states."""
    lines = [
        f"FPS: {fps:.1f}   People: {n_people}",
        (f"[T] Traj {'ON' if flags['draw_trajectory'] else 'OFF'}  "
         f"[A] Angles {'ON' if flags['draw_angles'] else 'OFF'}  "
         f"[S] Speed {'ON' if flags['draw_speed'] else 'OFF'}  "),
        "[Q / ESC] Quit",
    ]
    y = 24
    for line in lines:
        # Black stroke for readability on any background
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.52, (210, 240, 210), 1, cv2.LINE_AA)
        y += 22


def run(source, num_poses: int, max_distance: int, resize_w: int):
    if not Path(MODEL_PATH).exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}\n"
            "Download pose_landmarker_full.task from MediaPipe and put it in models/"
        )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    fps = cap.get(cv2.CAP_PROP_FPS) or DEFAULT_FPS

    estimator = PoseEstimator(MODEL_PATH, running_mode="VIDEO", num_poses=num_poses)
    tracker   = CentroidTracker(max_distance=float(max_distance))
    analyzer  = Analyzer(fps=fps)

    flags = dict(draw_trajectory=True, draw_angles=True, draw_speed=True)
    fps_times: list[float] = []

    cv2.namedWindow(WIN_NAME, cv2.WINDOW_NORMAL)
    print(f"\nSkeleton Tracking running — press Q or ESC to quit.\n")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Stream ended.")
                break

            if resize_w > 0:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (resize_w, int(h * resize_w / w)))

            t0 = time.perf_counter()
            poses    = estimator.detect(frame)
            poses    = tracker.update(poses)
            analyses = analyzer.update(poses)
            out      = draw_frame(frame, poses, analyses, **flags)
            t1 = time.perf_counter()

            fps_times.append(t1 - t0)
            if len(fps_times) > 30:
                fps_times.pop(0)
            live_fps = 1.0 / (sum(fps_times) / len(fps_times))

            draw_hud(out, flags, live_fps, len(poses))
            cv2.imshow(WIN_NAME, out)

            key = cv2.waitKey(1) & 0xFF
            action = KEYS.get(key)
            if action == 'quit':
                break
            elif action in flags:
                flags[action] = not flags[action]

            # Detect X button close (Windows-safe)
            try:
                if cv2.getWindowProperty(WIN_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except cv2.error:
                break

    finally:
        cap.release()
        estimator.close()
        cv2.waitKey(1)           # flush pending events before destroy
        cv2.destroyAllWindows()
        cv2.waitKey(1)           # second flush required on Windows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Human Skeleton Tracking")
    parser.add_argument("--source",   default="0",
                        help="Camera index or path to video file")
    parser.add_argument("--poses",    type=int, default=4,
                        help="Max simultaneous people (default: 4)")
    parser.add_argument("--distance", type=int, default=150,
                        help="Tracker max centroid distance px (default: 150)")
    parser.add_argument("--width",    type=int, default=960,
                        help="Resize input width px, 0 = no resize (default: 960)")
    args = parser.parse_args()

    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    run(source, args.poses, args.distance, args.width)