from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8n.pt")

# Display model information
model.info()

import cv2
from ultralytics import YOLO

# Load model
model = YOLO("yolov8n.pt")

# Capture video
cap = cv2.VideoCapture("traffic_video.mp4")

while True:
    ret, frame = cap.read()

    if not ret:
        break

    # Perform detection
    results = model(frame)

    # Display results
    annotated_frame = results[0].plot()
    cv2.imshow("Traffic Detection", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

import cv2
from datetime import datetime

# Capture evidence image
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

cv2.imwrite(f"evidence_{timestamp}.jpg", frame)

print("Evidence Saved Successfully")

from ultralytics import YOLO

# Load trained model
model = YOLO("best.pt")

print("Model Loaded Successfully")

from flask import Flask, render_template

app = Flask(__name__)

@app.route('/')
def dashboard():
    return render_template('dashboard.html')

if __name__ == "__main__":
    app.run(debug=True)