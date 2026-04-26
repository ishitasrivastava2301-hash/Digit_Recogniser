import streamlit as st
from PIL import Image
import numpy as np
import pickle
#loading model 

model = pickle.load(open("digit_model.pkl", "rb"))

st.title("Digit Classifier (Sklearn)")

uploaded_file = st.file_uploader("Upload digit image", type=["jpg", "png"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('L')  
    image = image.resize((8, 8))  

    st.image(image, caption="Processed Image")

    img_array = np.array(image)
    img_array = (img_array / 255.0) * 16

    img_array = img_array.reshape(1, -1)

    prediction = model.predict(img_array)

    st.subheader(f"Predicted Digit: {prediction[0]}")