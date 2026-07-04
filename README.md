# OptimusAutomate_ObjectDetectionApp

Object Detection App — built for the OptimusAutomate Virtual AI Internship (Task 3).

## Overview
A web app that detects objects in images using **YOLOv8** (pre-trained on the COCO dataset, 80 object classes). Supports both **image upload** and **webcam capture**, and draws bounding boxes with class labels and confidence scores on the output.

## Features
- Pre-trained YOLOv8n model (no training required — fast inference)
- Image upload (jpg/png) or live webcam snapshot
- Adjustable confidence threshold slider
- Bounding boxes + labels + confidence scores drawn directly on the image
- Detected objects listed below the image with per-object confidence

## Tech Stack
- Python
- Streamlit
- Ultralytics YOLOv8

## Setup
```bash
pip install -r requirements.txt
streamlit run app.py
```
The YOLOv8n weights (`yolov8n.pt`, ~6MB) download automatically on first run.

## How It Works
1. User uploads an image or takes a webcam photo.
2. The image is passed to YOLOv8, which runs a single forward pass to detect objects.
3. `result.plot()` draws bounding boxes, class labels, and confidence scores directly on the image.
4. A confidence threshold slider lets the user filter out low-confidence detections.

## Object Classes Detected
80 COCO classes, including: person, car, bicycle, dog, cat, laptop, cell phone, bottle, chair, backpack, and more.

## Results
- Model: YOLOv8n (nano) — chosen for fast inference suitable for a web demo
- Tested on sample images with multiple overlapping objects (people, vehicles, everyday items)
- Detection confidence threshold: 0.4 default (adjustable 0.1–1.0)

## Author
Alishba Ahmed — [GitHub](https://github.com/salishbaahmed)
