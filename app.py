import streamlit as st
import joblib
import numpy as np
import pandas as pd

# Page config
st.set_page_config(page_title="Heart Disease Predictor", page_icon="❤️", layout="centered")

# Load model
@st.cache_resource
def load_model():
    return joblib.load("heart_disease_model.joblib")

model = load_model()

# Title and description
st.title("❤️ Heart Disease Prediction")
st.markdown("""
Enter the patient details below to predict the likelihood of heart disease.
""")

# Create two columns for inputs
col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=1, max_value=120, value=50)
    sex = st.selectbox("Sex", options=[(1, "Male"), (0, "Female")], format_func=lambda x: x[1])[0]
    cp = st.selectbox("Chest Pain Type", options=[(0, "Typical Angina"), (1, "Atypical Angina"), (2, "Non-anginal Pain"), (3, "Asymptomatic")], format_func=lambda x: x[1])[0]
    trestbps = st.number_input("Resting Blood Pressure (mm Hg)", min_value=50, max_value=250, value=120)
    chol = st.number_input("Serum Cholestoral (mg/dl)", min_value=50, max_value=600, value=200)
    fbs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=[(1, "True"), (0, "False")], format_func=lambda x: x[1])[0]

with col2:
    restecg = st.selectbox("Resting ECG Results", options=[(0, "Normal"), (1, "ST-T Wave Abnormality"), (2, "Left Ventricular Hypertrophy")], format_func=lambda x: x[1])[0]
    thalach = st.number_input("Max Heart Rate Achieved", min_value=50, max_value=250, value=150)
    exang = st.selectbox("Exercise Induced Angina", options=[(1, "Yes"), (0, "No")], format_func=lambda x: x[1])[0]
    oldpeak = st.number_input("ST depression induced by exercise", min_value=0.0, max_value=10.0, value=1.0, step=0.1)
    slope = st.selectbox("Slope of the peak exercise ST segment", options=[(0, "Upsloping"), (1, "Flat"), (2, "Downsloping")], format_func=lambda x: x[1])[0]
    ca = st.slider("Number of major vessels (0-3) colored by flourosopy", 0, 3, 0)
    thal = st.selectbox("Thalium Stress Result", options=[(1, "Normal"), (2, "Fixed Defect"), (3, "Reversable Defect")], format_func=lambda x: x[1])[0]

# Prediction logic
if st.button("Analyze Results", use_container_width=True):
    # Prepare input features in the same order as training
    features = np.array([[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal]])
    
    # Calculate disease probability (class 0 is disease)
    disease_prob = model.predict_proba(features)[0][0]

    st.divider()
    
    if disease_prob >= 0.7:
        st.error(f"### 🚨 High Risk Detected")
        st.write(f"The model predicts a high likelihood (**{disease_prob:.1%}**) of heart disease. Please consult a doctor immediately.")
    elif 0.3 <= disease_prob < 0.7:
        st.warning(f"### ⚠️ Moderate / Borderline Risk")
        st.write(f"The model predicts a moderate likelihood (**{disease_prob:.1%}**) of heart disease. Lifestyle changes and medical consultation are recommended.")
    else:
        st.success(f"### ✅ Low Risk Detected")
        st.write(f"The model predicts a low likelihood (**{disease_prob:.1%}**) of heart disease. Maintain a healthy lifestyle!")
    
    st.info("Disclaimer: This tool is for educational purposes only and should not be used as a substitute for professional medical advice.")
