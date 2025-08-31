# src/app.py
import streamlit as st
import numpy as np
import joblib
import pandas as pd

# Load model and preprocessing tools
model = joblib.load("models/crop_model.joblib")
scaler = joblib.load("models/scaler.joblib")
le = joblib.load("models/label_encoder.joblib")

st.set_page_config(page_title="🌱 Crop Recommendation System", layout="centered")

st.title("🌱 Crop Recommendation System")
st.markdown("Enter soil and weather conditions to get the best crop recommendations.")

# User inputs
col1, col2, col3 = st.columns(3)

with col1:
    N = st.number_input("Nitrogen (N)", 0, 200, 50)
    P = st.number_input("Phosphorus (P)", 0, 200, 50)
    K = st.number_input("Potassium (K)", 0, 200, 50)

with col2:
    temperature = st.number_input("Temperature (°C)", -10.0, 60.0, 25.0)
    humidity = st.number_input("Humidity (%)", 0.0, 100.0, 60.0)

with col3:
    ph = st.number_input("pH Value", 0.0, 14.0, 6.5)
    rainfall = st.number_input("Rainfall (mm)", 0.0, 500.0, 100.0)

# Prediction
if st.button("Predict Crop"):
    sample = np.array([[N, P, K, temperature, humidity, ph, rainfall]])
    sample_scaled = scaler.transform(sample)

    # Prediction probabilities
    probs = model.predict_proba(sample_scaled)[0]
    crop_names = le.inverse_transform(np.arange(len(probs)))

    # Sort crops by probability
    prob_df = pd.DataFrame({"Crop": crop_names, "Probability": probs})
    prob_df = prob_df.sort_values(by="Probability", ascending=False)

    # Show Top 3
    st.subheader("✅ Top 3 Recommended Crops:")
    for i, row in prob_df.head(3).iterrows():
        st.write(f"**{row['Crop']}** - {row['Probability']:.2f}")

    
    st.subheader("📊 Probability Distribution (Top 5)")
    st.bar_chart(prob_df.set_index("Crop").head(5))
