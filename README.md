🚁 YOLOv8 Drone Detection & Tracking System
Complete end-to-end system for detecting, tracking, and monitoring drones using YOLOv8.

📋 Table of Contents
Features
Installation
Dataset Structure
Training
Inference
Tracking
Alert System
Model Export
Optimization Tips
Deployment
Troubleshooting
✨ Features
YOLOv8 Training: Train custom drone detection models
Real-time Detection: Process images, videos, and live webcam feeds
Multi-Drone Tracking: Track multiple drones with unique IDs using SORT
Restricted Zones: Define no-fly zones and trigger alerts
Model Export: Export to ONNX, TensorRT, TFLite, OpenVINO
Performance Monitoring: FPS tracking and latency metrics
Alert System: Intrusion detection with logging
🔧 Installation
Prerequisites
Python 3.8 - 3.11 (recommended: 3.10)
CUDA 11.8+ (optional, for GPU acceleration)
8GB+ RAM
GPU with 4GB+ VRAM (optional but recommended)
Setup Steps
bash
# Clone or download the project
cd drone_detector

# Create virtual environment
python -m venv drone_env

# Activate environment
# Windows:
drone_env\Scripts\activate
# Linux/Mac:
source drone_env/bin/activate

# Install dependencies
pip install -r requirements.txt

# Verify installation
yolo version
📁 Dataset Structure
Your dataset should be organized as follows:

dataset/
├── images/
│   ├── train/          # Training images (~80% of data)
│   │   ├── img001.jpg
│   │   ├── img002.jpg
│   │   └── ...
│   └── val/            # Validation images (~20% of data)
│       ├── img501.jpg
│       ├── img502.jpg
│       └── ...
└── labels/
    ├── train/          # Training labels (YOLO format)
    │   ├── img001.txt
    │   ├── img002.txt
    │   └── ...
    └── val/            # Validation labels
        ├── img501.txt
        ├── img502.txt
        └── ...
Label Format
Each .txt file contains one line per object:

class_id x_center y_center width height
For drones (single class):

0 0.5 0.5 0.2 0.15
All coordinates are normalized to [0, 1].

🏋️ Training
Option 1: Command Line (Quick Start)
bash
# Basic training
yolo detect train model=yolov8s.pt data=data.yaml epochs=100 imgsz=640 batch=16

# Advanced training with all parameters
yolo detect train \
  model=yolov8s.pt \
  data=data.yaml \
  epochs=100 \
  imgsz=640 \
  batch=16 \
  device=0 \
  patience=50 \
  optimizer=Adam

# For small drones (higher resolution)
yolo detect train model=yolov8n.pt data=data.yaml epochs=150 imgsz=1280 batch=8
Option 2: Python Script (Full Control)
bash
# Run training script
python train.py
The script will:

Verify dataset structure
Train YOLOv8 model
Evaluate on validation set
Save best model to models/best.pt
Generate training plots
Training Configuration
Edit train.py to customize:

python
CONFIG = {
    'model_size': 's',      # n, s, m, l, x
    'epochs': 100,          # Training epochs
    'imgsz': 640,          # Input size (640, 1280)
    'batch': 16,           # Batch size
    'patience': 50,        # Early stopping
}
Model Sizes
Model	Size	Speed	Accuracy
YOLOv8n	6.2MB	Fastest	Good
YOLOv8s	22MB	Fast	Better
YOLOv8m	52MB	Medium	Very Good
YOLOv8l	88MB	Slow	Excellent
YOLOv8x	136MB	Slowest	Best
Training Results
Results are saved in:

runs/detect/train/weights/best.pt - Best model
runs/detect/train/results.png - Training curves
runs/detect/train/confusion_matrix.png - Confusion matrix
🎯 Inference
Image Detection
bash
# Detect drones in single image
python predict_image.py --image test.jpg --show

# With custom confidence threshold
python predict_image.py --image test.jpg --conf 0.5 --show

# Batch process multiple images
for img in images/*.jpg; do
    python predict_image.py --image "$img"
done
Output: outputs/images/test_detected.jpg

Video Processing
bash
# Process video file
python predict_video.py --video drone_footage.mp4 --show

# High confidence only
python predict_video.py --video drone_footage.mp4 --conf 0.5

# Speed up by skipping frames
python predict_video.py --video drone_footage.mp4 --skip-frames 2
Output: outputs/videos/drone_footage_detected.mp4

Live Webcam Detection
bash
# Start webcam detection
python webcam_detect.py

# Use external camera
python webcam_detect.py --camera 1

# High resolution
python webcam_detect.py --width 1920 --height 1080

# Save recording
python webcam_detect.py --save
Controls:

q - Quit
s - Save screenshot
r - Reset statistics
🔍 Multi-Drone Tracking
Track multiple drones with consistent IDs across frames:

bash
# Track drones in video
python tracking_detect.py --video test.mp4 --show

# High confidence tracking
python tracking_detect.py --video test.mp4 --conf 0.5
Features:

Unique ID for each drone
Trajectory visualization
Consistent colors per ID
SORT tracking algorithm
Output: outputs/tracking/tracked_<timestamp>.mp4

🚫 Restricted Zone Alert System
Monitor no-fly zones and trigger alerts:

bash
# Run alert system
python alert_zone.py --video test.mp4 --show
Workflow:

Video loads, first frame appears
Click to define polygon zones
Press c to complete zone
Press q when done
System monitors zones and logs intrusions
Zone Types:

warning - Yellow zones (low priority)
critical - Orange zones (medium priority)
no-fly - Red zones (high priority)
Outputs:

outputs/alerts/alert_monitor_<timestamp>.mp4 - Annotated video
outputs/alerts/intrusion_log_<timestamp>.json - Intrusion log
Programmatic Zone Definition
python
from alert_zone import DroneAlertSystem

system = DroneAlertSystem(model_path='models/best.pt')

# Define rectangular zone
system.add_zone(
    name="Building Perimeter",
    points=[(100, 100), (500, 100), (500, 400), (100, 400)],
    alert_type='critical'
)

# Process video
system.process_video('test.mp4')
📦 Model Export
Export trained models for deployment:

bash
# Export to all formats
python export_models.py --format all

# Export specific format
python export_models.py --format onnx
python export_models.py --format tensorrt
python export_models.py --format tflite

# High resolution export
python export_models.py --format onnx --imgsz 1280

# Benchmark performance
python export_models.py --format onnx --benchmark
Supported Formats
Format	Platform	Use Case
ONNX	Cross-platform	General deployment
TensorRT	NVIDIA GPU	Maximum GPU performance
TFLite	Mobile/Edge	Android, iOS, Raspberry Pi
OpenVINO	Intel CPU/GPU	Intel hardware optimization
CoreML	Apple	iOS, macOS apps
Using Exported Models
python
from ultralytics import YOLO

# Load ONNX model
model = YOLO('models/exported/best.onnx')

# Load TensorRT model
model = YOLO('models/exported/best.engine')

# Run inference
results = model('test.jpg')
⚡ Optimization Tips
For Small Drone Detection
Increase Image Resolution
bash
   yolo detect train model=yolov8n.pt data=data.yaml imgsz=1280 epochs=150
Use Smaller Model
YOLOv8n is faster and better for small objects
More feature pyramid levels
Data Augmentation
Add scale augmentation
Increase mosaic augmentation
Use copy-paste augmentation
Anchor Optimization
YOLOv8 is anchor-free, but you can adjust:
python
   # In training config
   box=7.5  # Increase box loss weight
   dfl=1.5  # DFL loss for better localization
For Tiny Object Detection
bash
# Train with higher resolution and lighter model
yolo detect train \
  model=yolov8n.pt \
  data=data.yaml \
  epochs=200 \
  imgsz=1280 \
  batch=4 \
  box=10.0 \
  dfl=2.0
Increase FPS
Reduce Input Size
python
   results = model('image.jpg', imgsz=416)  # Faster but less accurate
Use FP16 (Half Precision)
python
   model = YOLO('models/best.pt')
   results = model('image.jpg', half=True)  # 2x faster on GPU
Use TensorRT
bash
   python export_models.py --format tensorrt
TensorRT can provide 5-10x speedup on NVIDIA GPUs

Batch Processing
python
   results = model(['img1.jpg', 'img2.jpg', 'img3.jpg'])
Skip Frames (Video)
bash
   python predict_video.py --video test.mp4 --skip-frames 2  # Process every 3rd frame
🚀 Deployment
Jetson Nano / Xavier
bash
# Install PyTorch for Jetson
wget https://nvidia.box.com/shared/static/...pytorch-1.12.0...whl
pip install torch-1.12.0...whl

# Install Ultralytics
pip install ultralytics

# Export to TensorRT
python export_models.py --format tensorrt --imgsz 640

# Run with TensorRT
python webcam_detect.py --model models/exported/best.engine
Optimization:

Use YOLOv8n (smallest model)
Lower resolution (416x416)
FP16 precision
TensorRT acceleration
Raspberry Pi 4
bash
# Install dependencies
sudo apt-get install python3-opencv
pip install ultralytics

# Use TFLite for best performance
python export_models.py --format tflite --int8

# Run inference with TFLite
# (Use tflite_runtime instead of full TensorFlow)
Cloud Deployment (AWS/Azure/GCP)
Docker Container
dockerfile
FROM ultralytics/ultralytics:latest

COPY models/best.pt /app/models/
COPY *.py /app/

WORKDIR /app

CMD ["python", "webcam_detect.py"]
Build and run:

bash
docker build -t drone-detector .
docker run --gpus all -p 8080:8080 drone-detector
REST API
python
from flask import Flask, request
from ultralytics import YOLO

app = Flask(__name__)
model = YOLO('models/best.pt')

@app.route('/detect', methods=['POST'])
def detect():
    image = request.files['image']
    results = model(image)
    return results.to_json()

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)
Web Application
Use ONNX.js or TensorFlow.js for browser inference:

bash
# Export to ONNX
python export_models.py --format onnx

# Convert to ONNX.js format
# Use onnx-web or tfjs-converter
🐛 Troubleshooting
Common Issues
1. CUDA Out of Memory
Solution:

bash
# Reduce batch size
yolo detect train ... batch=8

# Or reduce image size
yolo detect train ... imgsz=416
2. Low mAP / Poor Detection
Causes & Solutions:

Insufficient training data
Collect more images (aim for 5000+ per class)
Use data augmentation
Imbalanced dataset
Ensure validation set represents training set
Balance positive/negative examples
Wrong image size
For small drones: increase to 1280
For large drones: 640 is fine
Need more epochs
Train for 150-200 epochs for small objects
3. Slow Inference
Solutions:

Export to TensorRT (NVIDIA GPU)
Use FP16 precision
Reduce input resolution
Use smaller model (YOLOv8n)
Batch processing
4. False Positives
Solutions:

Increase confidence threshold
python
  results = model('image.jpg', conf=0.5)  # Default: 0.25
Add negative examples to training data
Train for more epochs
5. Dataset Errors
❌ Dataset not found
Solution:

Check paths in data.yaml
Verify folder structure
Ensure images and labels match
6. Import Errors
python
ModuleNotFoundError: No module named 'ultralytics'
Solution:

bash
pip install ultralytics --upgrade
Performance Benchmarks
Hardware	Model	Resolution	FPS
RTX 3090	YOLOv8s	640	120
RTX 3090	YOLOv8s + TensorRT	640	400+
RTX 3060	YOLOv8n	640	150
GTX 1080 Ti	YOLOv8n	640	90
Jetson Xavier	YOLOv8n + TensorRT	416	30
Jetson Nano	YOLOv8n + TensorRT	320	10
Raspberry Pi 4	YOLOv8n TFLite	320	3-5
CPU (i7-10700K)	YOLOv8n	640	15
📊 Project Statistics
Total Scripts: 8 Python files
Supported Formats: 6 export formats
Features: Detection, Tracking, Alerts, Export
Deployment: Desktop, Mobile, Edge, Cloud
📝 Citation
If you use this system in your research, please cite:

bibtex
@software{yolov8_drone_detection,
  title = {YOLOv8 Drone Detection and Tracking System},
  year = {2024},
  url = {https://github.com/ultralytics/ultralytics}
}
📄 License
This project uses the AGPL-3.0 License from Ultralytics YOLOv8.

🤝 Contributing
Contributions welcome! Please:

Fork the repository
Create feature branch
Commit changes
Push to branch
Open pull request
📧 Support
For issues and questions:

GitHub Issues: [Create Issue]
Documentation: Ultralytics Docs
Community: Ultralytics Discord
🙏 Acknowledgments
Ultralytics for YOLOv8
SORT for tracking algorithm
OpenCV community
Built with ❤️ using YOLOv8

Last Updated: 2024

