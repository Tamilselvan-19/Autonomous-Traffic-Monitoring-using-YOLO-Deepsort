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
| 🧮 **Vehicle Counting** | Automatic count of vehicles crossing a defined line |
| 🧭 **Direction Detection** | Detects vehicle movement direction (up/down/left/right) |
| ⚡ **Speed Estimation** | Approximate speed based on pixel displacement per frame |
| 📹 **Multi-Input Support** | Works with video files and live webcam streams |
| 🏙️ **Smart City Ready** | Scalable architecture for real-world deployment |
| 🖼️ **Violation Snapshots** | Saves frames of detected violations to `violations/` folder |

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
  ├──► Vehicle Counter (crossing line)
  ├──► Direction Detector (entry/exit)
  ├──► Speed Estimator (px/frame → km/h)
  └──► Violation Logger (snapshot save)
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

# Run on webcam
python traffic_surv.py --source 0
```

The output window displays:
- Bounding boxes with vehicle class labels
- Unique tracking IDs per vehicle
- Real-time vehicle count on screen
- Direction arrows and speed overlay

---

## 📁 Project Structure

```
Autonomous-Traffic-Monitoring-using-YOLO-Deepsort/
├── traffic_surv.py       # Main surveillance script
├── violations/           # Auto-saved violation snapshots
├── .gitignore
└── README.md
```

---

## 📊 Output & Results

| Metric | Description |
|---|---|
| **Detection FPS** | Real-time at 20–30 FPS on GPU |
| **Vehicle Classes** | Car, Truck, Bus, Motorbike, Bicycle |
| **Tracking Accuracy** | Consistent IDs with DeepSORT Re-ID features |
| **Speed Estimate** | Approximate km/h based on pixel-per-frame displacement |
| **Violation Logs** | Saved as timestamped PNG in `violations/` |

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
