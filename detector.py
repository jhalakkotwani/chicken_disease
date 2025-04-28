import streamlit as st
from PIL import Image
import numpy as np
import tensorflow as tf

# Load the pre-trained model
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('model.h5')  # Replace with your model path
    return model

model = load_model()

# Preprocess the image
def preprocess_image(image):
    img = image.resize((350, 230))  # Adjust to your model's input size
    img_array = np.array(img) / 255.0  # Normalize if required by the model
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array

# Predict function
def predict(image):
    preprocessed_image = preprocess_image(image)
    prediction = model.predict(preprocessed_image)
    return prediction

# Streamlit Interface
st.title("Breast Cancer Detection from X-ray Images")
st.write("Upload an X-ray image to get a prediction.")

# File uploader
uploaded_file = st.file_uploader("Choose an X-ray image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    st.write("")
    st.write("Classifying...")

    # Open and preprocess the image
    image = Image.open(uploaded_file)
    prediction = predict(image)

    # Display prediction result
    # Adjust the thresholds and labels based on your model
    if prediction[0][0] > 0.5:
        st.write("**Prediction:** Positive for Breast Cancer")
    else:
        st.write("**Prediction:** Negative for Breast Cancer")

    st.write(f"**Confidence:** {prediction[0][0]:.2f}")