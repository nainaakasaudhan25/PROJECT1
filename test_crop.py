import joblib
import numpy as np

# Load model and tools
model = joblib.load("crop_model.joblib")
scaler = joblib.load("scaler.joblib")
le = joblib.load("label_encoder.joblib")


# sample values: [N, P, K, temperature, humidity, ph, rainfall]
sample = np.array([[90, 42, 43, 20.5, 80, 6.5, 200]])

# scale input
sample_scaled = scaler.transform(sample)

# predict crop
pred = model.predict(sample_scaled)
pred_label = le.inverse_transform(pred)

proba = model.predict_proba(sample_scaled).max()

print("Predicted crop:", pred_label[0], "confidence:", round(proba, 3))
