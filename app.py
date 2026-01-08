# Streamlit App

import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load model
model = joblib.load('best_model.pkl')

st.set_page_config(page_title="Hydration Level Predictor", layout="centered")
st.title("💧 Hydration Level Predictor App")
st.write("Predict whether your hydration level is Good or Poor based on your daily routine and health data.")

# User inputs
age = st.slider("Age", 18, 70, 30)
gender = st.selectbox("Gender", ["Male", "Female"])
weight = st.slider("Weight (kg)", 45, 110, 70)
water_intake = st.slider("Daily Water Intake (liters)", 1.5, 5.5, 2.5)
activity = st.selectbox("Physical Activity Level", ["Low", "Moderate", "High"])
weather = st.selectbox("Weather", ["Cold", "Normal", "Hot"])

# Encode user inputs
gender_enc = 1 if gender=="Male" else 0
activity_enc = {"Low":0, "Moderate":1, "High":2}[activity]
weather_enc = {"Cold":0, "Normal":1, "Hot":2}[weather]

# Prepare input
input_data = np.array([[age, gender_enc, weight, water_intake, activity_enc, weather_enc]])

# Scale input using same logic as feature engineering
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
# Fit scaler on engineered numeric ranges (example mean and std from engineered_data)
scaler.mean_ = np.array([43.467667, 0, 76.8486, 2.852444, 0, 0]) # Example placeholder
scaler.scale_ = np.array([14.99894, 1, 18.74494, 0.835537, 1, 1]) # Example placeholder
input_data[:, [0,2,3]] = (input_data[:, [0,2,3]] - scaler.mean_[[0,2,3]]) / scaler.scale_[[0,2,3]]

# Predict
if st.button("Predict Hydration Level"):
    prediction = model.predict(input_data)[0]
    result = "Good ✅" if prediction==1 else "Poor ❌"
    st.subheader(f"Predicted Hydration Level: {result}")
