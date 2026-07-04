"""
OptimusAutomate Internship — Task 3: Object Detection App
Stack: Streamlit + Ultralytics YOLOv8 (pre-trained on COCO, 80 classes)
Supports: image upload + webcam snapshot, bounding boxes with labels + confidence scores.
"""

import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import io

# ---------------------------
# CONFIG
# ---------------------------
st.set_page_config(page_title="ObjectDetect — YOLOv8", page_icon="🔍", layout="centered")

MODEL_NAME = "yolov8n.pt"  # nano model: fast, good enough for demo. Auto-downloads on first run.

@st.cache_resource
def load_model():
    return YOLO(MODEL_NAME)

model = load_model()

# ---------------------------
# SESSION STATE (for reset)
# ---------------------------
if "widget_key_suffix" not in st.session_state:
    st.session_state.widget_key_suffix = 0

# ---------------------------
# UI
# ---------------------------
st.title("🔍 ObjectDetect — YOLOv8 Object Detection")
st.caption("Upload an image or use your webcam. Detects 80 common object classes (COCO dataset) with bounding boxes and confidence scores.")

with st.sidebar:
    st.header("⚙️ Settings")
    confidence = st.slider("Confidence threshold", 0.1, 1.0, 0.4, 0.05)
    st.divider()
    st.write("**Model:** YOLOv8n (nano)")
    st.write("**Classes:** 80 (COCO dataset)")
    st.write("e.g. person, car, dog, laptop, phone, bottle, chair...")
    st.divider()
    if st.button("🔄 Reset"):
        st.session_state.widget_key_suffix += 1
        st.rerun()

tab1, tab2 = st.tabs(["📁 Upload Image", "📷 Use Webcam"])

def run_detection(image: Image.Image):
    results = model.predict(source=image, conf=confidence, verbose=False)
    result = results[0]
    annotated = result.plot()  # numpy array (BGR), already has boxes+labels+scores drawn
    annotated_rgb = annotated[:, :, ::-1]  # BGR -> RGB for display

    st.image(annotated_rgb, caption="Detection Result", use_column_width=True)

    if len(result.boxes) == 0:
        st.info("No objects detected above this confidence threshold. Try lowering it.")
    else:
        st.subheader(f"Detected {len(result.boxes)} object(s):")
        for box in result.boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            conf = float(box.conf[0])
            st.write(f"- **{label}** — confidence: `{conf:.2f}`")

suffix = st.session_state.widget_key_suffix

with tab1:
    uploaded_file = st.file_uploader(
        "Choose an image", type=["jpg", "jpeg", "png"], key=f"uploader_{suffix}"
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Original Image", use_column_width=True)
        if st.button("Run Detection", key="upload_btn"):
            with st.spinner("Detecting objects..."):
                run_detection(image)

with tab2:
    camera_photo = st.camera_input("Take a photo", key=f"camera_{suffix}")
    if camera_photo is not None:
        image = Image.open(camera_photo).convert("RGB")
        if st.button("Run Detection", key="webcam_btn"):
            with st.spinner("Detecting objects..."):
                run_detection(image)