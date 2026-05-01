import streamlit as st
import numpy as np
from ultralytics import YOLO
from PIL import Image
from collections import defaultdict

st.set_page_config(page_title="YOLO Cloud App", layout="wide")

st.title("🎥 YOLOv8 Cloud Detection (FIXED)")

@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

conf = st.sidebar.slider("Confidence", 0.1, 1.0, 0.5)

mode = st.radio("Input", ["Upload Image", "Take Photo"])

frame = None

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

if frame is not None:
    results = model(frame, conf=conf)

    annotated = results[0].plot()

    st.image(annotated, caption="Detection Result")

else:
    st.info("Upload or take a photo to start")
