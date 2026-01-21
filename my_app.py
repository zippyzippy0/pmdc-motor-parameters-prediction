import streamlit as st
import numpy as np
import pandas as pd
import joblib

# =================================================
# LOAD MODEL, SCALERS, & TRAINING BOUNDS
# =================================================
model = joblib.load("pmdc_net1.pk1")
X_scaler = joblib.load("x_scaler1.pk1")
Y_scaler = joblib.load("y_scaler1.pk1")
feature_bounds = joblib.load("feature_bounds.pk1")

# =================================================
# FEATURE & TARGET DEFINITIONS
# =================================================
feature_cols = [
    "NominalVoltage_V",
    "NoLoadSpeed_rpm",
    "NominalTorque_mNm",
    "StallTorque_mNm",
    "NominalCurrent_A",
    "MaxOutput_W",
    "MechanicalTimeConstant_ms",
]

target_cols = [
    "ArmatureResistance_ohms",
    "ArmatureInductance_mH",
    "ElectricalConstant_V/krpm",
    "TorqueConstant_mNm/A",
    "RotorInertia_gcm^2",
    "DampingCoefficient",
]

target_labels = ["Ra", "La", "Ke", "Kt", "J", "B"]

# =================================================
# PAGE CONFIG
# =================================================
st.set_page_config(page_title="PMDC Predictor", layout="wide")
st.title("PMDC Motor Internal Parameter Predictor")

st.markdown("""
✔ Training-consistent preprocessing  
✔ Out-of-domain detection  
✔ Stable predictions  
✔ Side-by-side comparison  
""")

# =================================================
# DOMAIN CHECK + STABILITY CLAMP
# =================================================
def enforce_training_domain(df):
    df_safe = df.copy()
    out_of_domain = {}

    for col, (low, high) in feature_bounds.items():
        mask = (df_safe[col] < low) | (df_safe[col] > high)
        if mask.any():
            out_of_domain[col] = int(mask.sum())
            # clamp only to keep model stable
            df_safe[col] = df_safe[col].clip(low, high)

    return df_safe, out_of_domain


def predict_params(X_raw):
    # 1. Enforce training domain
    X_safe, ood = enforce_training_domain(X_raw)

    # 2. Scale
    X_scaled = X_scaler.transform(X_safe.values)

    # 3. Predict
    Y_scaled = model.predict(X_scaled)

    # 4. Safety clip (scaled space)
    Y_scaled = np.clip(Y_scaled, -5, 5)

    # 5. Inverse scale → log
    Y_log = Y_scaler.inverse_transform(Y_scaled)

    # 6. Log → physical
    Y = np.exp(Y_log)
    Y = np.maximum(Y, 1e-9)

    return Y, ood

# =================================================
# INPUT MODE
# =================================================
mode = st.radio("Choose input mode:", ["Manual Entry", "CSV Upload"])

# =================================================
# MANUAL ENTRY
# =================================================
if mode == "Manual Entry":

    st.subheader("Manual Datasheet Entry")

    col1, col2 = st.columns(2)

    with col1:
        v_nom = st.number_input("Nominal Voltage (V)", 18.0)
        no_load = st.number_input("No-Load Speed (rpm)", 5850.0)
        nom_torque = st.number_input("Nominal Torque (mNm)", 41.0)
        stall_torque = st.number_input("Stall Torque (mNm)", 128.0)

    with col2:
        nom_current = st.number_input("Nominal Current (A)", 1.4)
        max_power = st.number_input("Max Output Power (W)", 12.3)
        mech_tau = st.number_input("Mechanical Time Constant (ms)", 0.67)

    if st.button("Predict"):
        X_df = pd.DataFrame([[
            v_nom, no_load, nom_torque,
            stall_torque, nom_current,
            max_power, mech_tau
        ]], columns=feature_cols)

        Y_pred, ood = predict_params(X_df)

        

        out_df = pd.DataFrame({
            "Parameter": target_labels,
            "Predicted Value": Y_pred[0]
        })

        st.dataframe(out_df, use_container_width=True, hide_index=True)

# =================================================
# CSV UPLOAD
# =================================================
else:
    uploaded = st.file_uploader("Upload CSV", type="csv")

    if uploaded:
        df = pd.read_csv(uploaded)

        missing = set(feature_cols) - set(df.columns)
        if missing:
            st.error(f"Missing feature columns: {', '.join(missing)}")
            st.stop()

        Y_pred, ood = predict_params(df[feature_cols])

        if ood:
            st.warning(
                "Some rows contain values outside the training domain. "
                "They were clamped for stability."
            )

        pred_df = pd.DataFrame(
            Y_pred,
            columns=[f"{lbl}_Predicted" for lbl in target_labels]
        )

        comparison = pd.DataFrame()

        for col, lbl in zip(target_cols, target_labels):
            comparison[f"{lbl}_Actual"] = (
                df[col] if col in df.columns else np.nan
            )
            comparison[f"{lbl}_Predicted"] = pred_df[f"{lbl}_Predicted"]

        st.subheader("Actual vs Predicted (Side-by-Side)")
        st.dataframe(comparison.round(6), use_container_width=True)

        st.download_button(
            "Download Results",
            comparison.to_csv(index=False),
            "pmdc_actual_vs_predicted.csv",
            "text/csv"
        )

st.markdown("---")
st.caption("PMDC Predictor — training-domain-consistent deployment")
