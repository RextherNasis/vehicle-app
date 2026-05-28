import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np

# Load trained YOLO model
model = YOLO("best.pt")

st.title("Vehicle Detection using YOLOv8")

uploaded_file = st.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file)

    st.image(image, caption="Uploaded Image", use_container_width=True)

    # Convert image to numpy array
    image_np = np.array(image)

    # Run YOLO prediction
    results = model.predict(
        source=image_np,
        conf=0.25
    )

    # Plot results
    plotted = results[0].plot()

    st.image(
        plotted,
        caption="Detected Vehicles",
        use_container_width=True
    )
