# Skeleton Tracking Demo

Real-time human pose estimation and movement analysis using MediaPipe and OpenCV.

<img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python">
<img src="https://img.shields.io/badge/MediaPipe-Pose_Landmarker-green" alt="MediaPipe">
<img src="https://img.shields.io/badge/OpenCV-4.x-red" alt="OpenCV">

---

## Features

- **Pose estimation** — detects 13 body keypoints per person using MediaPipe Pose Landmarker
- **Multi-person tracking** — assigns stable IDs across frames with centroid-based tracking
- **Joint angle analysis** — computes knee, elbow, and hip angles in real time
- **Speed tracking** — estimates movement speed from frame-to-frame displacement
- **Rep counter** — counts repetitions based on joint angle thresholds
- **Trajectory trail** — visualizes movement path over recent frames

---

## Project Structure

```
.
├── models/
│   └── pose_landmarker_full.task   # MediaPipe model (download separately)
├── src/
│   ├── pose_estimator.py           # MediaPipe wrapper
│   ├── tracker.py                  # Centroid-based multi-person tracker
│   ├── analyzer.py                 # Angles, speed, rep counter
│   └── drawing.py                  # OpenCV rendering helpers
├── video/                          # Put test videos here
├── app.py                          # Entry point
└── requirements.txt
```

---

## Setup

**1. Clone and create a virtual environment**

```bash
python -m venv .venv
```

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Download the MediaPipe model**

Download `pose_landmarker_full.task` from the [MediaPipe Models page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker#models) and place it in the `models/` folder.

---

## Usage

**Webcam (default)**

```bash
python app.py
```

**Video file**

```bash
python app.py --source video/demo.mp4
```

**All options**

```bash
python app.py --source <0|path> --poses <n> --distance <px> --width <px>
```

| Argument | Default | Description |
|---|---|---|
| `--source` | `0` | Camera index or path to video file |
| `--poses` | `4` | Max number of people to track simultaneously |
| `--distance` | `150` | Max centroid distance (px) for tracker matching |
| `--width` | `960` | Resize input width before processing (0 = no resize) |

---

## Controls

Press these keys in the OpenCV window at any time:

| Key | Action |
|---|---|
| `T` | Toggle trajectory trail |
| `A` | Toggle joint angle overlay |
| `S` | Toggle speed overlay |
| `R` | Toggle rep counter |
| `Q` / `ESC` | Quit |

---

## Requirements

- Python 3.10+
- Webcam or video file
- See `requirements.txt` for Python packages