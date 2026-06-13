import cv2
import numpy as np
from ultralytics import YOLO
import smtplib
from email.message import EmailMessage
import time
import math

# =========================
# EMAIL CONFIG
# =========================
EMAIL = "adarshthota61@gmail.com"
PASSWORD = "vvop tznw iyth cjlg"
TO_EMAIL = "nikshithakompally08@gmail.com"

# =========================
# LOAD MODEL
# =========================
model = YOLO("yolov8n.pt")

VEHICLE_CLASSES = [2, 3, 5, 7]

# =========================
# EMAIL FUNCTION
# =========================
def send_email(image_path):
    try:
        msg = EmailMessage()
        msg['Subject'] = "🚨 Accident Detected!"
        msg['From'] = EMAIL
        msg['To'] = TO_EMAIL
        msg.set_content("Accident detected. See attached image.")

        with open(image_path, 'rb') as f:
            msg.add_attachment(f.read(), maintype='image', subtype='jpeg')

        with smtplib.SMTP_SSL('smtp.gmail.com', 465) as smtp:
            smtp.login(EMAIL, PASSWORD)
            smtp.send_message(msg)

        print("📧 Email sent!")

    except Exception as e:
        print("Email error:", e)

# =========================
# DISTANCE
# =========================
def dist(a, b):
    return math.sqrt((a[0]-b[0])**2 + (a[1]-b[1])**2)

# =========================
# MAIN
# =========================
def detect(video_path):
    cap = cv2.VideoCapture(video_path)

    prev_centers = []
    accident_triggered = False
    impact_frames = 0

    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1

        # SPEED IMPROVEMENT
        if frame_count % 2 != 0:
            cv2.imshow("Accident Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        results = model(frame, verbose=False)[0]

        centers = []
        boxes = []

        for box in results.boxes:
            cls = int(box.cls[0])

            if cls in VEHICLE_CLASSES:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                centers.append((cx, cy))
                boxes.append((x1, y1, x2, y2))

        accident = False

        # =========================
        # COLLISION LOGIC
        # =========================
        if prev_centers and not accident_triggered:
            for i in range(len(centers)):
                for j in range(i+1, len(centers)):

                    if i < len(prev_centers) and j < len(prev_centers):

                        d = dist(centers[i], centers[j])
                        prev_d = dist(prev_centers[i], prev_centers[j])

                        # Strong collision condition
                        if d < 60 and (prev_d - d) > 25:
                            impact_frames += 1
                        else:
                            impact_frames = max(0, impact_frames - 1)

        # Trigger only once
        if impact_frames >= 2 and not accident_triggered:
            accident = True
            accident_triggered = True

        # =========================
        # DRAW + ALERT
        # =========================
        if accident:
            print("🚨 ACCIDENT DETECTED (FINAL)")

            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 3)

            cv2.putText(frame, "ACCIDENT DETECTED",
                        (50,50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0,0,255), 3)

            cv2.imwrite("accident.jpg", frame)
            send_email("accident.jpg")

        else:
            for (x1, y1, x2, y2) in boxes:
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,255,0), 2)

        prev_centers = centers

        cv2.imshow("Accident Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# =========================
# RUN
# =========================
video = input("Enter video path: ")
detect(video)