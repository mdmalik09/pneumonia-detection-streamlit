import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# ---------------------------
# Load model (cached)
# ---------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model(
        "pneumonia_detector_resnet50_weighted.h5"
    )
    return model

model = load_model()

# ---------------------------
# UI
# ---------------------------
st.title("Pneumonia Detection from Chest X-Ray")
st.write("Upload a chest X-ray image to detect Pneumonia")

uploaded_file = st.file_uploader(
    "Choose a chest X-ray image",
    type=["jpg", "jpeg", "png"]
)

# ---------------------------
# Prediction
# ---------------------------
if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Uploaded X-ray",
        use_container_width=True
    )

    # Preprocessing (ResNet50 compatible)
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = model.predict(img_array)
    confidence = float(prediction[0][0])

    st.subheader("Prediction Result")

    if confidence >= 0.5:
        st.error(
            f"Pneumonia detected\nConfidence: {confidence * 100:.2f}%"
        )
    else:
        st.success(
            f"Normal\nConfidence: {(1 - confidence) * 100:.2f}%"
        )

