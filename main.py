import cv2
import numpy as np
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
from datetime import datetime
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict
import logging

# ================= CONFIG =================
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CONFIDENCE_THRESHOLD = 0.4
SPEED_THRESHOLD = 60
EVIDENCE_DIR = "evidence"

# ONLY VEHICLES
VEHICLE_CLASSES = ['car', 'motorcycle', 'bus', 'truck', 'bicycle']


# ================= MAIN CLASS =================
class TrafficViolationDetector:

    def __init__(self, model_path="tvd_model_best.pt"):
        try:
            self.model = YOLO(model_path)
            logger.info(f"Loaded custom model: {model_path}")
        except:
            logger.warning("Custom model failed → using yolov8n")
            self.model = YOLO("yolov8n.pt")

        self.track_history = defaultdict(list)

    # ================= SPEED =================
    def calculate_speed(self, positions):
        if len(positions) < 10:
            return 0
        p1, p2 = positions[-10], positions[-1]
        dist = np.linalg.norm(np.array(p1) - np.array(p2))
        return dist * 3

    # ================= DETECTION =================
    def detect_violations(self, frame, results):
        violations = []
        boxes = results.boxes

        if boxes is None:
            return violations

        for box in boxes:
            cls = int(box.cls[0].cpu().numpy())
            class_name = results.names[cls]

            # ✅ ONLY VEHICLES
            if class_name not in VEHICLE_CLASSES:
                continue

            track_id = int(box.id[0].cpu().numpy()) if box.id is not None else 0

            center = (
                (box.xyxy[0][0] + box.xyxy[0][2]) / 2,
                (box.xyxy[0][1] + box.xyxy[0][3]) / 2
            ).cpu().numpy()

            self.track_history[track_id].append(center)

            if len(self.track_history[track_id]) > 50:
                self.track_history[track_id].pop(0)

            speed = self.calculate_speed(self.track_history[track_id])

            if speed > SPEED_THRESHOLD:
                violations.append({
                    'type': 'Speeding',
                    'track_id': track_id,
                    'frame': frame.copy(),
                    'box': box.xyxy[0].cpu().numpy().tolist()
                })

        return violations

    # ================= DRAW =================
    def process_frame(self, frame):
        results = self.model.track(frame, persist=True, conf=CONFIDENCE_THRESHOLD)

        annotated_frame = frame.copy()
        detections = results[0].boxes

        violations = self.detect_violations(frame, results[0])

        for box in detections:
            cls = int(box.cls[0].cpu().numpy())
            class_name = results[0].names[cls]

            # ❌ SKIP PERSONS
            if class_name not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].cpu().numpy())
            track_id = int(box.id[0].cpu().numpy()) if box.id is not None else 0

            label = f"{class_name} ID:{track_id}"
            color = (0, 255, 0)

            # CHECK VIOLATION
            for v in violations:
                if v['track_id'] == track_id:
                    label = f"{v['type']} | ID:{track_id}"
                    color = (0, 0, 255)
                    break

            # DRAW BOX
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)

            # DRAW TEXT
            cv2.putText(annotated_frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # SAVE VIOLATIONS
        for violation in violations:
            self.save_evidence(violation)

        return annotated_frame

    # ================= SAVE =================
    def save_evidence(self, violation):
        Path(EVIDENCE_DIR).mkdir(exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"{violation['type']}_{timestamp}.jpg"
        path = Path(EVIDENCE_DIR) / filename

        frame = violation['frame']
        x1, y1, x2, y2 = map(int, violation['box'])

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
        cv2.imwrite(str(path), frame)

    # ================= VIDEO =================
    def process_video(self, video_path, output_path="output.mp4"):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            print("❌ Cannot open video")
            return

        # OUTPUT VIDEO WRITER (NO GUI)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(3))
        height = int(cap.get(4))

        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            annotated = self.process_frame(frame)
            out.write(annotated)

            frame_count += 1
            if frame_count % 30 == 0:
                print(f"Processed {frame_count} frames...")

        cap.release()
        out.release()

        print(f"\n✅ DONE → Output saved at: {output_path}")


# ================= RUN =================
if __name__ == "__main__":
    detector = TrafficViolationDetector()
    detector.process_video("sample_video1.mp4")