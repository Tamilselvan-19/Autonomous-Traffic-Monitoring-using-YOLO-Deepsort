# 🚦 Autonomous Traffic Monitoring using YOLO & DeepSORT

<div align="center">

![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFAA?style=for-the-badge&logo=yolo&logoColor=black)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![DeepSORT](https://img.shields.io/badge/DeepSORT-Tracking-FF6F00?style=for-the-badge)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)

**A real-time AI-powered traffic surveillance system that detects, tracks, and analyzes vehicles using YOLOv8 and DeepSORT — built for smart city and intelligent transportation applications.**

[Features](#-features) · [Architecture](#-system-architecture) · [Quick Start](#-quick-start) · [Usage](#-usage) · [Future Work](#-future-improvements)

</div>

---

## 📌 Overview

The **Intelligent Traffic Surveillance System** is a deep learning-based solution that automates vehicle monitoring from live video streams or recorded footage. It combines:

- **YOLOv8** — State-of-the-art object detection for real-time vehicle identification
- **DeepSORT** — Robust multi-object tracking with persistent unique IDs across frames
- **Speed Estimation** — Approximate vehicle speed calculation from frame displacement
- **Direction Analysis** — Entry/exit and directional flow detection per lane
- **Vehicle Counting** — Automated count per vehicle class in real time

The system requires **no cloud APIs** and runs entirely on local hardware with a standard GPU or CPU.

---

## ✨ Features

| Feature | Details |
|---|---|
| 🚗 **Real-Time Detection** | YOLOv8 detects cars, trucks, bikes, buses per frame |
| 🔢 **Unique Vehicle IDs** | DeepSORT assigns and maintains consistent IDs across frames |
| 🧮 **Vehicle Counting** | Unique confirmed vehicles seen, shown live in the HUD |
| 🧭 **Direction Detection** | Dominant-axis direction per vehicle (up/down/left/right) |
| ⚡ **Speed Estimation** | Camera-relative px/s from pixel displacement × FPS, EMA-smoothed |
| 📹 **Multi-Input Support** | Works with video files, webcams, and stream URLs (`--source`) |
| 🏙️ **Smart City Ready** | Scalable architecture for real-world deployment |
| 🖼️ **Violation Snapshots** | Optional (off by default): one JPEG per flagged track to `violations/` |

---

## 🏗️ System Architecture

```
Video Input (File / Webcam)
         │
         ▼
  Frame Extraction (OpenCV)
         │
         ▼
  YOLOv8 Object Detection
  ┌──────────────────────┐
  │ Detected Bounding    │
  │ Boxes + Class Labels │
  └──────────────────────┘
         │
         ▼
  DeepSORT Multi-Object Tracker
  ┌───────────────────────────────┐
  │ Assign Unique ID per Vehicle  │
  │ Maintain Track Across Frames  │
  └───────────────────────────────┘
         │
         ▼
  Analytics Engine
  ├──► Vehicle Counter (unique vehicles seen)
  ├──► Direction Detector (dominant axis)
  ├──► Speed Estimator (px/frame × FPS → px/s, EMA-smoothed)
  └──► Violation Logger (optional snapshot, once per flagged track)
         │
         ▼
  Annotated Output Video / Display
```

---

## ⚡ Quick Start

### Prerequisites

- Python 3.9+
- pip
- GPU recommended (NVIDIA CUDA) for real-time performance

### 1. Clone the repository

```bash
git clone https://github.com/Tamilselvan-19/Autonomous-Traffic-Monitoring-using-YOLO-Deepsort.git
cd Autonomous-Traffic-Monitoring-using-YOLO-Deepsort
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

<details>
<summary>Core dependencies</summary>

```
ultralytics
opencv-python
numpy
torch
torchvision
deep-sort-realtime
```

</details>

### 3. Download YOLOv8 weights

> ⚠️ Model weights are not included in the repository. Download them from Ultralytics before running.

```bash
# Weights are auto-downloaded on first run, or manually:
from ultralytics import YOLO
model = YOLO("yolov8n.pt")  # nano | small | medium | large | xlarge
```

### 4. Run the system

```bash
python traffic_surv.py
```

> Press **Q** to stop the program at any time.

---

## 🖥️ Usage

```bash
# Run on a video file
python traffic_surv.py --source path/to/video.mp4

# Run on webcam (default)
python traffic_surv.py --source 0

# Faster on weak hardware: detect every 2nd frame, track in between
python traffic_surv.py --source traffic.mp4 --detect-every 2

# Headless benchmark (no window/annotation overhead, prints stats)
python traffic_surv.py --source traffic.mp4 --no-display --max-frames 300

# Save one snapshot per overspeeding / wrong-direction vehicle
python traffic_surv.py --source traffic.mp4 --speed-limit 600 --expected-direction UP
```

All flags: `python traffic_surv.py --help`. Speeds are in px/s (camera-relative —
calibrate with `--speed-limit` for your viewpoint). Violation snapshots are
**off by default** and taken at most once per vehicle.

The output window displays:
- Bounding boxes with vehicle class labels
- Unique tracking IDs per vehicle
- Real-time vehicle count on screen
- Direction arrows and speed overlay

---

## 🚀 Live Web Demo (Render)

`demo/index.html` is a self-contained browser demo (no build step):

- **Default on load:** live E39 Bergen highway video (Statens vegvesen)
  auto-starts with detection + tracking. There is no simulated feed.
- **Upload a video** (button or drag-and-drop): the stage switches to your
  video and vehicles are detected/tracked in-browser with TensorFlow.js
  COCO-SSD (lazy-loaded, throttled inference). Files never leave the browser.
- **Live highway video:** continuous HLS streams from Statens vegvesen
  (Norway, NLOD 2.0 open licence) — E39 Bergen, E6 Lillehammer, E16 Lærdal,
  F587 Arna — with detection, tracking, and speed on the live feed.
- **Live highway camera:** official open-data snapshot cameras — Hong Kong
  Transport Department (~60s refresh), DriveBC (BC, OGL), Caltrans
  (California), Fintraffic Digitraffic (Finland, CC BY 4.0) — with per-frame
  vehicle detection/counts and source attribution. Snapshot feeds are
  detection-only (no tracking/speed at 60s+ cadence); use Upload for those.
- **Back to default demo** returns to the simulated feed.

Deploy on [Render](https://render.com) (free static site): push this branch,
then Render Dashboard → **New → Blueprint** → connect this repository
(select branch `optimize/perf-fixes` until merged) → **Apply**.
`render.yaml` publishes the `demo/` directory.

## 📁 Project Structure

```
Autonomous-Traffic-Monitoring-using-YOLO-Deepsort/
├── traffic_surv.py       # Main surveillance script
├── requirements.txt
├── tests/                # Unit tests for the pure helpers (no ML stack needed)
├── demo/                 # Self-contained live web demo (deployable on Render)
├── render.yaml           # Render Blueprint for the static demo
├── violations/           # Optional violation snapshots (git-ignored frames)
├── .gitignore
└── README.md
```

---

## 📊 Output & Results

| Metric | Description |
|---|---|
| **Detection FPS** | Hardware-dependent — measure locally with `--no-display --max-frames 300` |
| **Vehicle Classes** | Car, Truck, Bus, Motorcycle, Bicycle (COCO ids) |
| **Tracking Accuracy** | Consistent IDs with DeepSORT Re-ID features |
| **Speed Estimate** | Camera-relative px/s (displacement × FPS ÷ frame gap), EMA-smoothed |
| **Violation Logs** | Optional; one JPEG per flagged track in `violations/` |

### Performance tuning

- `--detect-every 2|3` — biggest CPU win: detector (and DeepSORT embedding)
  run on a subset of frames while the tracker coasts between detections.
- `--imgsz 416` and `yolov8n.pt` (default) — smaller input, faster inference.
- FP16 is enabled automatically on CUDA; force with `--half` / `--no-half`,
  or pin inference with `--device 0` / `--device cpu`.
- Vehicle class filtering happens inside Ultralytics (`classes=[...]`) and
  boxes are transferred in one bulk `boxes.data` conversion per frame.
- `--no-display` skips annotation entirely when no output video is requested.
- Live cameras use a 1-frame OpenCV buffer to cut display latency.

---

## 🔮 Future Improvements

- 🎯 Accurate speed calculation using camera calibration & homography
- 🪖 Helmet and seatbelt violation detection
- 🔤 License plate recognition (OCR integration)
- 🚨 Traffic rule violation detection (red-light, wrong-way)
- ☁️ Cloud-based analytics dashboard
- ⚡ Edge AI deployment (Jetson Nano, Raspberry Pi)
- 🗺️ Multi-camera feed support with unified tracking

---

## 🤝 Contributing

Contributions are welcome! Please:

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Commit your changes: `git commit -m 'Add your feature'`
4. Push and open a Pull Request

---

## ⚠️ Note

> Large files such as YOLO model weights and sample videos are **not included** in this repository due to size constraints. Please download YOLOv8 weights separately from [Ultralytics](https://github.com/ultralytics/ultralytics).

---

## 👤 Author

**Tamilselvan** — [@Tamilselvan-19](https://github.com/Tamilselvan-19)

---

<div align="center">
  <sub>Built with ❤️ using YOLOv8 · DeepSORT · OpenCV · PyTorch</sub>
</div>
