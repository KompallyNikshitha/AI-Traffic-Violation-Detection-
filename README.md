# AI Traffic Violation Detection System

## Overview

AI Traffic Violation Detection System is an intelligent computer vision-based solution designed to automatically detect and monitor traffic violations in real time. The system uses deep learning and object detection techniques to identify vehicles, detect violations, and generate evidence for enforcement purposes.

The project aims to improve road safety, reduce manual monitoring efforts, and provide automated traffic law enforcement.

---

## Features

### Vehicle Detection

* Detects cars, bikes, trucks, buses, and other vehicles.
* Real-time object tracking and monitoring.

### Traffic Violation Detection

* Helmet violation detection.
* Triple riding detection.
* Speeding detection.
* Accident detection.
* Ambulance detection and priority management.

### Evidence Management

* Automatic evidence generation.
* Violation logging and storage.
* Challan generation support.
* Dashboard for reviewing detected violations.

### Analytics Dashboard

* View detected violations.
* Search and filter records.
* Visualize traffic monitoring results.

---

## Project Structure

```text
AI_Traffic_Violation_Detector/
│
├── dashboard/
├── utils/
├── violations/
├── main.py
├── train_model.py
├── train_and_detect.py
├── ambulance_detection.py
├── accident_detection.py
├── evidence_manager.py
├── requirements.txt
└── README.md
```

---

## Technologies Used

* Python
* OpenCV
* YOLO (Object Detection)
* NumPy
* Pandas
* Flask / Streamlit Dashboard
* Deep Learning Models
* Computer Vision

---

## Installation

### Clone Repository

```bash
git clone https://github.com/KompallyNikshitha/AI-Traffic-Violation-Detection-.git
cd AI-Traffic-Violation-Detection-
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Running the Project

### Start Main Detection System

```bash
python main.py
```

### Train Model

```bash
python train_model.py
```

### Launch Dashboard

```bash
python dashboard.py
```

---

## Workflow

1. Capture traffic video stream.
2. Detect vehicles using AI models.
3. Analyze vehicle behavior.
4. Detect traffic violations.
5. Store evidence and violation details.
6. Display results on dashboard.
7. Generate reports and challans.

---

## Future Enhancements

* Automatic Number Plate Recognition (ANPR)
* Real-time cloud deployment
* Integration with smart city infrastructure
* Mobile application support
* Traffic congestion prediction
* Multi-camera monitoring

---

## Contributors

**Nikshitha Kompally**

---

## License

This project is developed for educational and research purposes.
