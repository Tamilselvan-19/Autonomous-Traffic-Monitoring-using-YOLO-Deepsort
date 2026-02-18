# Advanced Traffic Surveillance using YOLO + DeepSORT

from ultralytics import YOLO
import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
import math

print("Starting system...")

# Load YOLO model
model = YOLO("yolov8n.pt")

# DeepSORT tracker
tracker = DeepSort(max_age=30)

# Video path
video_path = r"C:\Users\TAMILSELVAN\OneDrive\Documents\Desktop\New folder\traffic3.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("Video not found. Opening webcam...")
    cap = cv2.VideoCapture(0)

# Store previous positions for speed & direction
vehicle_memory = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO detection
    results = model(frame)[0]

    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        cls = int(box.cls[0])

        label = results.names[cls]

        # Only traffic vehicles
        if label in ["car", "bus", "truck", "motorbike", "bicycle"]:
            detections.append(([x1, y1, x2 - x1, y2 - y1], conf, label))

    # DeepSORT tracking
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, w, h = map(int, track.to_ltrb())

        cx = int((l + w) / 2)
        cy = int((t + h) / 2)

        # Speed & direction
        if track_id in vehicle_memory:
            px, py = vehicle_memory[track_id]

            dist = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            speed = dist * 2  # approximate speed

            if cy < py:
                direction = "UP"
            else:
                direction = "DOWN"
        else:
            speed = 0
            direction = "NA"

        vehicle_memory[track_id] = (cx, cy)

        # Draw box
        cv2.rectangle(frame, (l, t), (w, h), (0, 255, 0), 2)

        # Show info
        text = f"ID:{track_id} Speed:{int(speed)} Dir:{direction}"
        cv2.putText(frame, text, (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

    cv2.imshow("Advanced Traffic Surveillance", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
