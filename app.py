# app.py
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load models and scalers
model = joblib.load("model//pmdc_net.pk1")
X_scaler = joblib.load("model//x_scaler.pk1")
Y_scaler = joblib.load("model//y_scaler.pk1")



# Feature list (10 features)
feature_names = [
    "NominalVoltage_V", "NoLoadSpeed_rpm", "NominalTorque_mNm", "StallTorque_mNm",
    "NominalCurrent_A", "MaxOutput_W", "StallCurrent_A", "MechanicalTimeConstant_ms",
    "FrictionTorque_mNm", "NominalSpeed_rpm"
]

target_names = ["Ra", "La", "Ke", "Kt", "J", "B"]

# Page config
st.set_page_config(page_title="PMDC Predictor", layout="wide")

st.title("PMDC Motor Internal Parameter Predictor")
st.markdown("""
Predict Ra, La, Ke, Kt, J, B from 10 datasheet values.

**Model Performance (R² scores):**
- High confidence: Ke (0.94), Kt (0.93), Ra (0.70)
- Moderate: B (0.85)
- Lower confidence: J (0.33), La (0.48)
""")

def predict_params(X_input):
    # 1. Scale inputs
    X_scaled = X_scaler.transform(X_input)
    
    # 2. Model predicts (scaled log space)
    Y_pred_s = model.predict(X_scaled)
    
    # 3. Inverse scale (→ log space)
    Y_pred_log = Y_scaler.inverse_transform(Y_pred_s)
    
    # 4. Clip to prevent overflow
    Y_pred_log = np.clip(Y_pred_log, -20, 20)
    
    # 5. Convert from log to original scale
    Y_pred = np.exp(Y_pred_log)
    
    # 6. Ensure non-negative
    Y_pred = np.maximum(Y_pred, 1e-6)
    
    return Y_pred
# Input mode
mode = st.radio("Choose input mode:", ["Manual Entry", "CSV Upload"])

if mode == "Manual Entry":
    st.subheader("Enter motor datasheet parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        v_nom = st.number_input("Nominal Voltage (V)", value=12.0, format="%.2f")
        no_load_speed = st.number_input("No-Load Speed (rpm)", value=5000.0, format="%.1f")
        nom_torque = st.number_input("Nominal Torque (mNm)", value=10.0, format="%.2f")
        stall_torque = st.number_input("Stall Torque (mNm)", value=50.0, format="%.2f")
        nom_current = st.number_input("Nominal Current (A)", value=1.0, format="%.3f")
    
    with col2:
        max_output = st.number_input("Max Output Power (W)", value=5.0, format="%.2f")
        stall_current = st.number_input("Stall Current (A)", value=5.0, format="%.3f")
        mech_time = st.number_input("Mechanical Time Constant (ms)", value=10.0, format="%.4f")
        friction_torque = st.number_input("Friction Torque (mNm)", value=1.0, format="%.2f")
        nom_speed = st.number_input("Nominal Speed (rpm)", value=4500.0, format="%.1f")
    
    if st.button("Predict Parameters"):
        # Build input (10 features)
        X_input = np.array([[
            v_nom, no_load_speed, nom_torque, stall_torque, nom_current,
            max_output, stall_current, mech_time, friction_torque, nom_speed
        ]])
        
        # Predict with non-negative constraint
        Y_pred = predict_params(X_input)
        
        # Display
        st.subheader("Predicted Parameters")
        
        results = pd.DataFrame({
            "Parameter": target_names,
            "Value": Y_pred[0],
            "Unit": ["Ohms", "mH", "V/krpm", "mNm/A", "gcm²", "—"]
        })
        
        st.dataframe(results, use_container_width=True, hide_index=True)
        
        
elif mode == "CSV Upload":
    st.subheader("Upload CSV File")
    
    st.markdown(f"""
    Required columns (any order):
    
    {', '.join(feature_names)}
    """)
    
    uploaded = st.file_uploader("Select CSV file", type=["csv"])
    
    if uploaded:
        df_input = pd.read_csv(uploaded)
        
        missing = set(feature_names) - set(df_input.columns)
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            st.success(f"Loaded {len(df_input)} motors")
            st.dataframe(df_input.head(10), use_container_width=True)
            
            if st.button("Predict All"):
                # Extract features in correct order
                X_input = df_input[feature_names].values
                
                # Predict with non-negative constraint
                Y_pred = predict_params(X_input)
                
                # Combine
                results = pd.DataFrame(Y_pred, columns=target_names)
                combined = pd.concat([df_input.reset_index(drop=True), results], axis=1)
                
                st.subheader("Predictions")
                st.dataframe(combined, use_container_width=True)
                
                # Download
                csv_out = combined.to_csv(index=False)
                st.download_button(
                    "Download CSV",
                    data=csv_out,
                    file_name="predictions.csv",
                    mime="text/csv"
                )

st.markdown("---")
st.caption("PMDC Parameter Prediction | 10-feature model")
