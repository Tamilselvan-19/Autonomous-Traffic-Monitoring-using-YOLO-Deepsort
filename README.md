🚀 Intelligent Traffic Surveillance System

  🧠 Project Description

This project is an AI-based real-time traffic monitoring system that detects, tracks, and analyzes vehicles using deep learning. It uses YOLOv8 for object detection and DeepSORT for tracking vehicles across video frames. The system provides vehicle counting, direction analysis, and approximate speed estimation, which are useful for smart city and intelligent transportation applications.

  🎯 Motivation

Traffic congestion and road safety are major challenges in modern cities. Traditional surveillance systems require manual monitoring, which is inefficient. This project demonstrates how computer vision and deep learning can automate traffic monitoring and improve safety and efficiency.

  🚀 Features

✔ Real-time vehicle detection
✔ Multi-object tracking
✔ Unique ID for each vehicle
✔ Vehicle counting
✔ Direction detection
✔ Speed estimation (approximate)
✔ Supports video and webcam input
✔ Scalable for smart city applications
 
   🛠 Technologies Used

Python

OpenCV

YOLOv8 by Ultralytics

DeepSORT

NumPy

PyTorch

  📂 Project Structure

Intelligent-Traffic-Surveillance-System/
│
├── traffic_surv.py
├── README.md
├── requirements.txt
├── .gitignore
└── sample_video/

  ⚙ Installation
  
Step 1: Clone the repository
git clone https://github.com/your-username/Intelligent-Traffic-Surveillance-System.git

Step 2: Navigate to project folder
cd Intelligent-Traffic-Surveillance-System

Step 3: Install dependencies
pip install -r requirements.txt

  ▶ Usage

Run the system:

python traffic_surv.py


Press Q to stop the program.

  📊 Results

The system successfully detects and tracks multiple vehicles in real time and provides analytics such as traffic density and vehicle movement. This demonstrates the potential of deep learning in building intelligent traffic systems.


  Future Improvements

🔹 Accurate speed calculation using camera calibration
🔹 Helmet and seatbelt detection
🔹 License plate recognition
🔹 Traffic rule violation detection
🔹 Cloud-based dashboard
🔹 Edge AI deployment

  💡 Note

Large files such as model weights and videos are not included in the repository. Please download YOLO weights separately when running the project.

  🤝 Contribution

Contributions and suggestions are welcome.
