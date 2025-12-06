# 🚁 YOLOv8 Drone Detection System

A real-time **Drone Detection System** built using **Ultralytics YOLOv8**. This project aims to accurately detect drones from video streams, CCTV feeds, and aerial footage using state-of-the-art deep learning models.

---

## 📌 Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Architecture](#project-architecture)
- [Dataset](#dataset)
- [Model Training](#model-training)
- [Inference](#inference)
- [Real-Time Detection](#real-time-detection)
- [Future Enhancements](#future-enhancements)
- [How to Run](#how-to-run)
- [Contributors](#contributors)
- [License](#license)

---

## 🧾 Overview

With the growing use of drones across industries and concerns over unauthorized aerial activity, detecting drones effectively has become crucial for security and surveillance. This project uses **YOLOv8**, a cutting-edge object detection model, to detect UAVs (Unmanned Aerial Vehicles) in images and video streams.

---

## ⭐ Features

✔️ High-speed real-time drone detection  
✔️ Trained using YOLOv8 with custom dataset  
✔️ Works on images, videos, and webcam streams  
✔️ Configurable confidence threshold and NMS  
✔️ Exportable models for Edge devices (ONNX, TensorRT, CoreML)  
✔️ Lightweight and production-ready architecture

---

## 🛠️ Tech Stack

| Category | Tools |
|---------|-------|
| Model | YOLOv8s / YOLOv8m |
| Framework | PyTorch, Ultralytics |
| Languages | Python |
| Visualization | OpenCV, Matplotlib |
| Deployment | Flask / FastAPI (optional) |
| Hardware | CPU / GPU enabled |

---

## 🏗️ Project Architecture

Data → Preprocessing → Training → Model Evaluation → Inference → Deployment

---

## 📂 Dataset

- Dataset used: **Custom Drone Dataset**
- Classes: `drone`, `background` (extendable based on requirements)
- Format: **YOLO annotation format**
- Images: High-resolution drone images captured from multiple angles and scenarios


---

## 🏋️ Model Training

Install dependencies and train the model:

pip install ultralytics  
yolo train model=yolov8s.pt data=drone.yaml epochs=50 imgsz=640 batch=8

Modify training configurations in `drone.yaml` based on dataset structure.

---

## 🔍 Inference

Detect drones from an image:  
yolo predict model=runs/detect/train/weights/best.pt source=sample.jpg

Detect drones from a video:  
yolo predict model=best.pt source=drone_video.mp4

---

## 🎥 Real-Time Detection

Run webcam-based real-time detection:  
yolo predict model=best.pt source=0

The model draws bounding boxes, confidence scores, and drone labels in real-time.

---

## 🚀 Future Enhancements

🔸 Drone type classification (civilian/military)  
🔸 Multi-object tracking using DeepSORT + YOLOv8  
🔸 Edge deployment on NVIDIA Jetson / Raspberry Pi  
🔸 Cloud-based monitoring dashboard  
🔸 GPS-based drone geofencing alerts  

---

## ▶️ How to Run

git clone https://github.com/PavanShelat/drone_detector.git  
cd drone_detector.git  
pip install -r requirements.txt  
python app.py

---

## 👨‍💻 Contributors

**Pavan Shelat**

---

## 📝 License

This project is licensed under the **MIT License**.

---
