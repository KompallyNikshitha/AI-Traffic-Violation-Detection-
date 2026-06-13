import os
import cv2
import json
import numpy as np
import threading
import tkinter as tk
from tkinter import filedialog, ttk, messagebox
from datetime import datetime
from PIL import Image, ImageTk
from ultralytics import YOLO

class TrafficMonitorApp:
    def __init__(self, window):
        self.window = window
        self.window.title("AI Traffic Violation System - SIGCE 2026")
        self.window.geometry("1100x650")

        # Variables
        self.video_path = None
        self.is_running = False
        self.model = YOLO("yolov8n.pt") 
        # Added 'violations' to the counter
        self.counts = {"car": 0, "motorcycle": 0, "violations": 0, "total": 0}
        self.tracked_ids = set() 
        self.violation_history = set() # To prevent double-logging same violation

        self.setup_ui()

    def setup_ui(self):
        header = tk.Label(self.window, text="SIGCE 2-Wheeler Violation Detection System", 
                          font=("Arial", 20, "bold"), bg="#2c3e50", fg="white")
        header.pack(fill=tk.X)

        self.notebook = ttk.Notebook(self.window)
        self.tab_monitor = ttk.Frame(self.notebook)
        self.tab_logs = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_monitor, text="Live Monitoring")
        self.notebook.add(self.tab_logs, text="Violation Logs")
        self.notebook.pack(expand=1, fill="both")

        # Monitor Tab
        self.video_label = tk.Label(self.tab_monitor, bg="black")
        self.video_label.pack(side=tk.LEFT, padx=10, pady=10)

        self.stats_frame = tk.Frame(self.tab_monitor)
        self.stats_frame.pack(side=tk.RIGHT, fill=tk.Y, padx=20)

        self.lbl_stats = tk.Label(self.stats_frame, text="System Ready", font=("Arial", 12), justify=tk.LEFT)
        self.lbl_stats.pack(pady=20)
        
        # Log Table - Added 'Violation' column
        self.tree = ttk.Treeview(self.tab_logs, columns=("ID", "Type", "Violation", "Time"), show='headings')
        self.tree.heading("ID", text="Vehicle ID")
        self.tree.heading("Type", text="Vehicle Type")
        self.tree.heading("Violation", text="Violation Detected")
        self.tree.heading("Time", text="Timestamp")
        self.tree.pack(expand=1, fill="both")

        btn_frame = tk.Frame(self.window)
        btn_frame.pack(fill=tk.X, pady=10)
        
        tk.Button(btn_frame, text="Select Video", command=self.select_video).pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Start System", command=self.start_thread, bg="#27ae60", fg="white").pack(side=tk.LEFT, padx=5)
        tk.Button(btn_frame, text="Stop System", command=self.stop_monitoring, bg="#c0392b", fg="white").pack(side=tk.LEFT, padx=5)

    def select_video(self):
        self.video_path = filedialog.askopenfilename(filetypes=[("Video files", "*.mp4 *.avi")])
        if self.video_path:
            messagebox.showinfo("Loaded", f"File: {os.path.basename(self.video_path)}")

    def start_thread(self):
        if not self.video_path:
            messagebox.showerror("Error", "Please select a video!")
            return
        self.is_running = True
        threading.Thread(target=self.process_video, daemon=True).start()

    def stop_monitoring(self):
        self.is_running = False

    def process_video(self):
        cap = cv2.VideoCapture(self.video_path)
        
        while cap.isOpened() and self.is_running:
            ret, frame = cap.read()
            if not ret: break

            results = self.model(frame, verbose=False, conf=0.5)[0]
            detections = results.boxes.data.tolist()
            
            # Separate bikes and people for comparison
            bikes = [d for d in detections if int(d[5]) == 3] # class 3: motorcycle
            people = [d for d in detections if int(d[5]) == 0] # class 0: person

            for bike in bikes:
                bx1, by1, bx2, by2, bscore, _ = bike
                bid = int(bx1 + by1) # Pseudo-ID for this example
                
                # Count people overlapping with the bike box
                riders = 0
                for person in people:
                    px1, py1, px2, py2, pscore, _ = person
                    # Simple overlap check: center of person in bike box
                    pcx, pcy = (px1 + px2) / 2, (py1 + py2) / 2
                    if bx1 < pcx < bx2 and by1 < pcy < by2:
                        riders += 1

                # Update stats
                if bid not in self.tracked_ids:
                    self.tracked_ids.add(bid)
                    self.counts["motorcycle"] += 1
                    self.counts["total"] += 1

                # Detect Triple Riding Violation
                is_violation = False
                v_text = "None"
                if riders >= 3:
                    is_violation = True
                    v_text = "Triple Riding"
                    if bid not in self.violation_history:
                        self.violation_history.add(bid)
                        self.counts["violations"] += 1
                        self.tree.insert("", 0, values=(bid, "Motorcycle", v_text, datetime.now().strftime("%H:%M:%S")))

                # UI Visuals
                color = (0, 0, 255) if is_violation else (0, 255, 0)
                cv2.rectangle(frame, (int(bx1), int(by1)), (int(bx2), int(by2)), color, 2)
                cv2.putText(frame, f"Bike ID:{bid} Riders:{riders}", (int(bx1), int(by1)-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Update Labels
            self.lbl_stats.config(text=f"Total Vehicles: {self.counts['total']}\n"
                                       f"Motorcycles: {self.counts['motorcycle']}\n"
                                       f"Violations Logged: {self.counts['violations']}")

            # Convert for Tkinter
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(frame_rgb).resize((800, 500))
            img_tk = ImageTk.PhotoImage(image=img)
            self.video_label.config(image=img_tk)
            self.video_label.image = img_tk

        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    root = tk.Tk()
    app = TrafficMonitorApp(root)
    root.mainloop()