import streamlit as st
import numpy as np
from ultralytics import YOLO
from PIL import Image
from collections import defaultdict
import time

st.set_page_config(page_title="YOLO Cloud App", layout="wide")

st.title("🎥 YOLOv8 Cloud Detection (FIXED)")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

conf = st.sidebar.slider("Confidence", 0.1, 1.0, 0.5)

mode = st.radio("Input", ["Upload Image", "Take Photo"])

alert_object = st.sidebar.text_input("🔔 Alert Object (optional)")
show_logs = st.sidebar.checkbox("📝 Show Logs")
enable_count = st.sidebar.checkbox("📊 Enable Counting")

frame = None

# -----------------------------
# STATE (ADDED FEATURES)
# -----------------------------
object_counts = defaultdict(int)
detection_log = []

# -----------------------------
# INPUT HANDLING (UNCHANGED LOGIC)
# -----------------------------
if mode == "Upload Image":
    file = st.file_uploader("Upload image", type=["jpg", "png", "jpeg"])
    if file:
        image = Image.open(file)
        frame = np.array(image)

elif mode == "Take Photo":
    cam = st.camera_input("Camera")
    if cam:
        image = Image.open(cam)
        frame = np.array(image)

# -----------------------------
# PROCESS IMAGE
# -----------------------------
if frame is not None:
    results = model(frame, conf=conf)

    annotated = results[0].plot()

    boxes = results[0].boxes

    # -----------------------------
    # SAFE DETECTION HANDLING
    # -----------------------------
    if boxes is not None:
        for box in boxes:
            cls = int(box.cls[0])
            label = model.names[cls]
            conf_score = float(box.conf[0])

            # COUNTING
            if enable_count:
                object_counts[label] += 1

            # ALERT
            if alert_object and label.lower() == alert_object.lower():
                st.warning(f"⚠️ ALERT: {label} detected!")

            # LOGGING
            detection_log.append(
                f"{time.strftime('%H:%M:%S')} - {label} ({conf_score:.2f})"
            )

    st.image(annotated, caption="Detection Result", use_column_width=True)

# -----------------------------
# OBJECT COUNT DISPLAY
# -----------------------------
st.markdown("---")
st.header("📊 Object Counts")

if enable_count:
    if object_counts:
        for obj, count in object_counts.items():
            st.write(f"{obj}: {count}")
    else:
        st.write("No objects counted yet.")

# -----------------------------
# LOGS
# -----------------------------
st.markdown("---")
st.header("📝 Detection Logs")

if show_logs:
    st.write(detection_log[-20:] if detection_log else "No detections yet.")
