import streamlit as st
import numpy as np
import cv2
from ultralytics import YOLO
from collections import defaultdict
import time

# -----------------------------
# PAGE SETUP
# -----------------------------
st.set_page_config(page_title="YOLO Object Detector", layout="wide")

st.title("🎥 YOLOv8 Object Detection (Cloud Fixed)")
st.markdown("Works on Streamlit Cloud (NO cv2 webcam loop)")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

# -----------------------------
# SIDEBAR
# -----------------------------
conf = st.sidebar.slider("Confidence", 0.1, 1.0, 0.5)

mode = st.sidebar.radio(
    "Input Mode",
    ["📷 Upload Image", "📸 Take Photo"]
)

# -----------------------------
# OBJECT COUNTER
# -----------------------------
object_counts = defaultdict(int)

# -----------------------------
# IMAGE INPUT
# -----------------------------
frame = None

if mode == "📷 Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "png", "jpeg"])

    if uploaded_file is not None:
        file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

elif mode == "📸 Take Photo":
    camera_img = st.camera_input("Take a photo")

    if camera_img is not None:
        file_bytes = np.asarray(bytearray(camera_img.read()), dtype=np.uint8)
        frame = cv2.imdecode(file_bytes, 1)

# -----------------------------
# PROCESS IMAGE
# -----------------------------
if frame is not None:
    results = model.track(frame, persist=True, conf=conf)

    annotated = results[0].plot()

    # show output
    st.image(annotated, channels="BGR", caption="Detected Image")

    # -------------------------
    # OBJECT COUNTING
    # -------------------------
    if results[0].boxes is not None:
        for box in results[0].boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            object_counts[label] += 1

    st.subheader("📊 Detected Objects")
    for obj, count in object_counts.items():
        st.write(f"{obj}: {count}")

else:
    st.info("Upload an image or take a photo to start detection")

# -----------------------------
# FOOTER
# -----------------------------
st.markdown("---")
st.markdown("✔ Cloud-safe version (no OpenCV webcam loop)")
