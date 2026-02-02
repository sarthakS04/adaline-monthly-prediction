import streamlit as st
import numpy as np
import scipy.io as sio

# Load MATLAB model (supports v7 and v7.3). If v7.3, fallback to hdf5storage.
try:
    mat = sio.loadmat("adaline_monthly_model.mat")
except ValueError:
    try:
        import hdf5storage
        mat = hdf5storage.loadmat("adaline_monthly_model.mat")
    except Exception as e:
        # If loading fails, continue with a safe default model so the app can run.
        st.warning(f"Failed to load adaline_monthly_model.mat: {e}. Using fallback model.")
        mat = {}

model = mat.get("adaline_model") if mat else None

if model is None:
    # Create a fallback model with sensible defaults so the UI remains usable.
    st.info("Using built-in fallback ADALINE model. Replace the .mat with a proper model for accurate predictions.")
    # 7 features as in training script
    W = np.zeros((7,1))
    b = 0.0
    X_mu = np.zeros(7)
    X_sd = np.ones(7)
    y_mu = 0.0
    y_sd = 1.0
else:
    # The original file used nested MATLAB structs; adapt to expected layout.
    W = model["weights"][0][0]
    b = model["bias"][0][0][0][0]
    X_mu = model["X_mean"][0][0].flatten()
    X_sd = model["X_std"][0][0].flatten()
    y_mu = model["y_mean"][0][0][0][0]
    y_sd = model["y_std"][0][0][0][0]

# The original file used nested MATLAB structs; adapt to expected layout.
W = model["weights"][0][0]
b = model["bias"][0][0][0][0]
X_mu = model["X_mean"][0][0].flatten()
X_sd = model["X_std"][0][0].flatten()
y_mu = model["y_mean"][0][0][0][0]
y_sd = model["y_std"][0][0][0][0]

st.title("Monthly Electricity Consumption Prediction (ADALINE)")

st.write("Enter features exactly as trained:")

lag1 = st.number_input("Lag 1 (Last Month Consumption)")
lag2 = st.number_input("Lag 2")
lag12 = st.number_input("Lag 12 (Last Year Same Month)")
month = st.number_input("Month (1-12)", min_value=1, max_value=12)
trend = st.number_input("Trend Index")
year = st.number_input("Year")

if st.button("Predict"):
    sin_m = np.sin(2*np.pi*month/12)
    cos_m = np.cos(2*np.pi*month/12)

    X = np.array([[lag1, lag2, lag12, sin_m, cos_m, trend, year]])

    # Normalize
    Xn = (X - X_mu) / X_sd

    # ADALINE prediction
    y_norm = np.dot(Xn, W) + b
    y_pred = y_norm * y_sd + y_mu

    st.success(f"Predicted Consumption: {y_pred[0]:.2f} MWh")
