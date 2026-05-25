## 2. Autonomous-Traffic-Monitoring-using-YOLO-Deepsort

---

# 🚦 Intelligent Traffic Surveillance System

A real-time AI-powered traffic monitoring system that detects, tracks, and analyzes vehicles using deep learning. Built with YOLOv8 for object detection and DeepSORT for multi-object tracking.

## 🎯 Motivation

Traffic congestion and road safety are major challenges in modern cities. Traditional surveillance systems require manual monitoring, which is inefficient. This project demonstrates how computer vision and deep learning can automate traffic monitoring to improve safety and efficiency.

## ✨ Features

- ✅ Real-time vehicle detection
- ✅ Multi-object tracking with unique IDs per vehicle
- ✅ Vehicle counting
- ✅ Direction detection (entry/exit)
- ✅ Approximate speed estimation
- ✅ Supports video file and webcam input
- ✅ Scalable for smart city applications

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Core language |
| YOLOv8 (Ultralytics) | Object detection |
| DeepSORT | Multi-object tracking |
| OpenCV | Video processing |
| PyTorch | Deep learning backend |
| NumPy | Numerical operations |

## 📁 Project Structure

```
Autonomous-Traffic-Monitoring-using-YOLO-Deepsort/
├── traffic_surv.py      # Main surveillance script
├── violations/          # Detected violation snapshots
├── .gitignore
└── README.md
```

## ⚙️ Installation

```bash
# Step 1: Clone the repository
git clone https://github.com/Tamilselvan-19/Autonomous-Traffic-Monitoring-using-YOLO-Deepsort.git
cd Autonomous-Traffic-Monitoring-using-YOLO-Deepsort

# Step 2: Install dependencies
pip install -r requirements.txt
```

## ▶️ Usage

```bash
python traffic_surv.py
```

Press **Q** to stop the program.

## 💡 Note

Large files such as YOLO model weights and video inputs are **not included** in the repository. Please download the YOLOv8 weights separately from [Ultralytics](https://github.com/ultralytics/ultralytics) before running.

## 🔮 Future Improvements

- Accurate speed calculation using camera calibration
- Helmet and seatbelt detection
- License plate recognition
- Traffic rule violation detection
- Cloud-based analytics dashboard
- Edge AI deployment (Jetson Nano, Raspberry Pi)

## 🤝 Contributing

Contributions and suggestions are welcome! Feel free to open an issue or submit a pull request.

---

---
