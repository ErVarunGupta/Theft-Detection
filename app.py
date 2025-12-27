import streamlit as st
import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="Electricity Theft Detection",
    layout="wide"
)

st.title("⚡ Smart Electricity Theft Detection System")
st.markdown("AI-based anomaly & theft detection using smart meter data")

# --------------------------------------------------
# LOAD MODELS (CACHED)
# --------------------------------------------------
@st.cache_resource
def load_models():
    lstm = tf.keras.models.load_model("models/lstm_autoencoder.keras")
    cnn_lstm = tf.keras.models.load_model("models/cnn_lstm_autoencoder.keras")
    scaler = joblib.load("models/scaler.pkl")
    return lstm, cnn_lstm, scaler

lstm_ae, cnn_lstm_ae, scaler = load_models()

# --------------------------------------------------
# CONSTANTS
# --------------------------------------------------
FEATURES = [
    "v_r", "v_y", "v_b",
    "i_r", "i_y", "i_b",
    "wh_imp", "wh_exp",
    "lsfrequency"
]

SEQ_LEN = 48
TH_ANOMALY = 0.25
TH_THEFT = 0.40

# --------------------------------------------------
# MODEL FUNCTIONS
# --------------------------------------------------
def create_sequences(data, seq_len):
    seqs = []
    for i in range(len(data) - seq_len):
        seqs.append(data[i:i+seq_len])
    return np.array(seqs)

def get_anomaly_score(X_seq):
    recon = lstm_ae.predict(X_seq, verbose=0)
    return np.mean((X_seq - recon)**2, axis=(1,2))

def get_theft_score(X_seq):
    recon = cnn_lstm_ae.predict(X_seq, verbose=0)
    return np.mean((X_seq - recon)**2, axis=(1,2))

def final_decision(anom, theft):
    if theft > TH_THEFT:
        return "⚠️ THEFT"
    elif anom > TH_ANOMALY:
        return "⚠️ ANOMALY"
    else:
        return "✅ NORMAL"

# --------------------------------------------------
# INFERENCE LOGIC
# --------------------------------------------------
def run_inference(df):

    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values(["msn", "ts"])

    results = []

    for meter_id, meter_df in df.groupby("msn"):

        if len(meter_df) <= SEQ_LEN:
            continue

        X = meter_df[FEATURES]
        X_scaled = scaler.transform(X)

        X_seq = create_sequences(X_scaled, SEQ_LEN)
        if len(X_seq) == 0:
            continue

        anom_val = np.mean(get_anomaly_score(X_seq))
        theft_val = np.mean(get_theft_score(X_seq))

        results.append({
            "msn": meter_id,
            "anomaly_score": round(anom_val, 4),
            "theft_score": round(theft_val, 4),
            "status": final_decision(anom_val, theft_val)
        })

    return pd.DataFrame(results)

# --------------------------------------------------
# FILE UPLOAD
# --------------------------------------------------
uploaded_file = st.file_uploader(
    "📂 Upload Smart Meter CSV File",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
    st.success("File uploaded successfully!")
    st.dataframe(df.head())

# --------------------------------------------------
# RUN BUTTON
# --------------------------------------------------
if st.button("🔍 Run Theft Detection"):

    if uploaded_file is None:
        st.error("Please upload a CSV file first.")
    else:
        with st.spinner("Analyzing meter data..."):
            st.session_state.results_df = run_inference(df)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------
if "results_df" in st.session_state:

    results_df = st.session_state.results_df

    st.subheader("📊 Detection Summary")

    col1, col2, col3 = st.columns(3)
    col1.metric("⚠️ THEFT", int((results_df["status"] == "⚠️ THEFT").sum()))
    col2.metric("⚠️ ANOMALY", int((results_df["status"] == "⚠️ ANOMALY").sum()))
    col3.metric("✅ NORMAL", int((results_df["status"] == "✅ NORMAL").sum()))

    st.subheader("📋 Meter-wise Results")
    st.dataframe(results_df)

    st.subheader("📈 Status Distribution")
    st.bar_chart(results_df["status"].value_counts())

    csv = results_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Download Report",
        csv,
        "theft_detection_report.csv",
        "text/csv"
    )
