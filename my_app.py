import streamlit as st
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# -------------------------------------------------
# Load models and scalers (exported from notebook)
# -------------------------------------------------
model = joblib.load("export//pmdc_net.pk1")
X_scaler = joblib.load("export//x_scaler.pk1")
Y_scaler = joblib.load("export//y_scaler.pk1")

# -------------------------------------------------
# Column names as in the notebook CSV
# -------------------------------------------------
# 10 rated datasheet features (from df_cleaned_feature_cols)
feature_cols = [
    "NominalVoltage_V",
    "NoLoadSpeed_rpm",
    "NominalTorque_mNm",
    "StallTorque_mNm",
    "NominalCurrent_A",
    "MaxOutput_W",
    "MechanicalTimeConstant_ms",
    #"StallCurrent_A",
    #"FrictionTorque_mNm",
    #"NominalSpeed_rpm",
    #"MaxEfficiency_%",

]

target_cols_6 = [
    "ArmatureResistance_ohms",   # Ra
    "ArmatureInductance_mH",     # La
    "ElectricalConstant_V/krpm", # Ke
    "TorqueConstant_mNm/A",      # Kt
    "RotorInertia_gcm^2",        # J
    "DampingCoefficient",        # B
]

# Short labels for display
target_labels = ["Ra", "La", "Ke", "Kt", "J", "B"]
target_units = ["Ohms", "mH", "V/krpm", "mNm/A", "gcm²", "—"]

# -------------------------------------------------
# Page config
# -------------------------------------------------
st.set_page_config(page_title="PMDC Predictor", layout="wide")

st.title("PMDC Motor Internal Parameter Predictor")
st.markdown("""
Predict Ra, La, Ke, Kt, J, B from 10 datasheet values.

**Model Performance (R² scores from offline validation):**
- High confidence: Ke (0.94), Kt (0.93), Ra (0.70)
- Moderate: B (0.85)
- Lower confidence: J (0.33), La (0.48)

For CSV uploads that also contain the true internal parameters,
the app computes percentage accuracy (100 − MAPE) and shows Predicted vs Actual plots.
""")


# -------------------------------------------------
# Prediction helper
# -------------------------------------------------
def predict_params(X_input: np.ndarray) -> np.ndarray:
    # 1. Scale inputs
    X_scaled = X_scaler.transform(X_input)

    # 2. Model predicts (scaled log space)
    Y_pred_s = model.predict(X_scaled)

    # 3. Inverse scale (log space)
    Y_pred_log = Y_scaler.inverse_transform(Y_pred_s)

    # 4. Clip to prevent overflow
    Y_pred_log = np.clip(Y_pred_log, -20, 20)

    # 5. Convert from log to original scale
    Y_pred = np.exp(Y_pred_log)

    # 6. Ensure non-negative
    Y_pred = np.maximum(Y_pred, 1e-6)

    return Y_pred


# -------------------------------------------------
# Input mode selector
# -------------------------------------------------
mode = st.radio("Choose input mode:", ["Manual Entry", "CSV Upload"])

# -------------------------------------------------
# MANUAL ENTRY
# -------------------------------------------------
if mode == "Manual Entry":
    st.subheader("Enter motor datasheet parameters")

    col1, col2 = st.columns(2)

    with col1:
        v_nom = st.number_input("Nominal Voltage (V)", value=18.0, format="%.2f")
        no_load_speed = st.number_input("No-Load Speed (rpm)", value=5850.0, format="%.1f")
        nom_torque = st.number_input("Nominal Torque (mNm)", value=41.0, format="%.3f")
        stall_torque = st.number_input("Stall Torque (mNm)", value=128.0, format="%.2f")

    with col2:
        nom_current = st.number_input("Nominal Current (A)", value=1.4, format="%.3f")
        max_output = st.number_input("Max Output Power (W)", value=12.377, format="%.3f")
        mech_time = st.number_input("Mechanical Time Constant (ms)", value=0.671, format="%.4f")

    if st.button("Predict Parameters"):
        X_input = np.array([[
            v_nom, no_load_speed, nom_torque, stall_torque, nom_current,
            max_output, mech_time
        ]])

        Y_pred = predict_params(X_input)

        st.subheader("Predicted Internal Parameters")

        df_show = pd.DataFrame({
            "Parameter": target_labels,
            "Column": target_cols_6,
            "Value": Y_pred[0],
            "Unit": target_units,
        })

        st.dataframe(df_show, use_container_width=True, hide_index=True)


# -------------------------------------------------
# CSV UPLOAD
# -------------------------------------------------
elif mode == "CSV Upload":
    st.subheader("Upload CSV File")

    st.markdown(f"""
**Required feature columns** (any order, exactly as in the training notebook):

- {', '.join(feature_cols)}

**Optional (to compute accuracy & plots)** – true internal parameters:

- {', '.join(target_cols_6)}
""")

    uploaded = st.file_uploader("Select CSV file", type=["csv"])

    if uploaded:
        df_input = pd.read_csv(uploaded)

        # Check required features
        missing = set(feature_cols) - set(df_input.columns)
        if missing:
            st.error(f"Missing feature columns: {', '.join(missing)}")
        else:
            st.success(f"Loaded {len(df_input)} motors")
            st.dataframe(df_input.head(10), use_container_width=True)

            if st.button("Predict All"):
                # Extract features in correct order
                X_input = df_input[feature_cols].values

                # Predict
                Y_pred = predict_params(X_input)
                pred_df = pd.DataFrame(Y_pred, columns=[f"{c}_pred" for c in target_cols_6])

                # Combine
                combined = pd.concat([df_input.reset_index(drop=True), pred_df], axis=1)

                st.subheader("Predictions")
                st.dataframe(combined, use_container_width=True)

                # Download combined CSV
                csv_out = combined.to_csv(index=False)
                st.download_button(
                    "Download CSV with Predictions",
                    data=csv_out,
                    file_name="pmdc_predictions.csv",
                    mime="text/csv",
                )

                # -------------------------------
                # Accuracy metrics & plots
                # -------------------------------
                true_available = all(col in df_input.columns for col in target_cols_6)

                if true_available:
                    st.subheader("Model Performance on Uploaded Data")

                    metrics = []
                    for t_name, t_label in zip(target_cols_6, target_labels):
                        y_true = df_input[t_name].values
                        y_pred = pred_df[f"{t_name}_pred"].values

                        eps = 1e-8
                        ape = np.abs(y_true - y_pred) / (np.abs(y_true) + eps)
                        acc = np.mean(np.maximum(0, 1 - ape)) * 100
                        mape = np.mean(ape) * 100


                        metrics.append({
                            "Parameter": t_label,
                            "Column": t_name,
                            "MAPE_%": mape,
                            "Accuracy_%": acc,
                        })

                    metrics_df = pd.DataFrame(metrics)
                    st.dataframe(metrics_df, use_container_width=True)

                    avg_acc = metrics_df["Accuracy_%"].mean()
                    st.metric("Average Accuracy (all parameters)", f"{avg_acc:.2f}%")

                    # Predicted vs Actual plot
                    st.subheader("Predicted vs Actual Plot")

                    param_to_plot = st.selectbox(
                        "Select parameter to visualize",
                        target_labels,
                    )

                    if param_to_plot:
                        idx = target_labels.index(param_to_plot)
                        col_true = target_cols_6[idx]
                        col_pred = f"{col_true}_pred"

                        y_true = df_input[col_true].values
                        y_pred = pred_df[col_pred].values

                        fig, ax = plt.subplots()
                        ax.scatter(y_true, y_pred, alpha=0.7, label="Samples")

                        min_val = min(y_true.min(), y_pred.min())
                        max_val = max(y_true.max(), y_pred.max())
                        ax.plot([min_val, max_val], [min_val, max_val], "r--", label="Ideal y=x")

                        ax.set_xlabel("Actual")
                        ax.set_ylabel("Predicted")
                        ax.set_title(f"{param_to_plot}: Predicted vs Actual")
                        ax.legend()
                        ax.grid(alpha=0.3)

                        st.pyplot(fig)

                else:
                    st.info(
                        "True internal parameter columns "
                        f"({', '.join(target_cols_6)}) were not found in the CSV, "
                        "so percentage accuracy and Predicted vs Actual plots are disabled."
                    )

st.markdown("---")
st.caption("PMDC Parameter Prediction | 10-feature model")
