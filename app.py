import streamlit as st
import pandas as pd
import joblib
import os
import re

DATA_PATH = "processed.csv"
MODEL_PATH = "model.pkl"


# ---------- Helpers ----------

@st.cache_data
def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


@st.cache_resource
def load_model(path=MODEL_PATH):
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def compute_anomalies(df: pd.DataFrame, model):
    """Use the trained Isolation Forest pipeline to compute anomaly scores."""
    if df is None or model is None:
        return None, None, None

    # Expecting 'message' and 'process' columns from processed.csv / parsed logs
    X = df[["message", "process"]].copy()

    features = model["features"].transform(X)
    clf = model["clf"]

    scores = clf.decision_function(features)   # higher = more normal
    labels = clf.predict(features)            # 1 = normal, -1 = anomaly

    df = df.copy()
    df["anomaly_score"] = -scores            # invert: higher = more anomalous
    df["anomaly_label"] = labels

    anomalies = df[df["anomaly_label"] == -1].copy()
    anomalies = anomalies.sort_values("anomaly_score", ascending=False)

    # Strong anomalies = top 5% by anomaly_score
    if len(df) > 0:
        threshold = df["anomaly_score"].quantile(0.95)
        strong_anomalies = df[df["anomaly_score"] >= threshold].copy()
        strong_anomalies = strong_anomalies.sort_values("anomaly_score", ascending=False)
    else:
        strong_anomalies = df.iloc[0:0].copy()

    return df, anomalies, strong_anomalies


LOG_PATTERN = r'^(\w{3}\s+\d+\s+\d+:\d+:\d+)\s+(\S+)\s+([^:]+):\s+(.*)$'


def parse_log_lines(lines):
    """Parse raw auth.log style lines into a DataFrame similar to processed.csv."""
    rows = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        m = re.match(LOG_PATTERN, line)
        if m:
            timestamp, host, process, message = m.groups()
        else:
            # Fallback: treat whole line as message
            timestamp, host, process, message = None, None, None, line
        rows.append((timestamp, host, process, message))

    if not rows:
        return None

    df = pd.DataFrame(rows, columns=["timestamp", "host", "process", "message"])
    df["message"] = df["message"].astype(str)
    df["process"] = df["process"].fillna("unknown").astype(str)
    return df


# ---------- Streamlit UI ----------

st.set_page_config(
    page_title="Log Anomaly Detection Demo",
    page_icon="🕵️",
    layout="wide"
)

st.title("🕵️ System Log Anomaly Detection – Demo UI")

st.write(
    "This demo uses an **Isolation Forest** model on system logs "
    "to highlight suspicious events like failed logins, invalid users, etc."
)

# Sidebar
st.sidebar.header("Options")
view = st.sidebar.radio(
    "Choose view",
    ["Overview (Trained Logs)", "Upload New auth.log"]
)

# Load base data & model
base_df = load_data()
model = load_model()

if model is None:
    st.error("Model not found (model.pkl). Please run `train.py` first.")
if base_df is None:
    st.warning("Base data (processed.csv) not found. Please run `preprocess.py` first.")

# ---------- View 1: Overview on trained data ----------
if view == "Overview (Trained Logs)":
    st.subheader("📊 Overview of Existing Logs (processed.csv)")

    if base_df is not None and model is not None:
        full_df, anomalies, strong_anomalies = compute_anomalies(base_df, model)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total log lines", len(full_df))
        with col2:
            st.metric("Detected anomalies", len(anomalies))
        with col3:
            st.metric("Strong anomalies (top 5%)", len(strong_anomalies))

        st.markdown("### 📁 Sample of All Logs")
        st.dataframe(
            full_df[["timestamp", "process", "message", "anomaly_score", "anomaly_label"]]
            .head(50),
            use_container_width=True,
            height=400
        )

        st.markdown("### 🚨 Detected Anomalies")
        st.dataframe(
            anomalies[["timestamp", "process", "message", "anomaly_score"]]
            .head(50),
            use_container_width=True,
            height=400
        )

        st.markdown("### 🔥 Strong Anomalies (Top 5% by Score)")
        st.dataframe(
            strong_anomalies[["timestamp", "process", "message", "anomaly_score"]]
            .head(50),
            use_container_width=True,
            height=400
        )

        # Simple chart: anomalies per process
        st.markdown("### 📈 Anomalies per Process")
        if len(anomalies) > 0:
            counts = anomalies["process"].value_counts().reset_index()
            counts.columns = ["process", "count"]
            st.bar_chart(counts.set_index("process"))
        else:
            st.info("No anomalies detected with current settings.")
    else:
        st.info("Run preprocessing and training scripts first to see this view.")

# ---------- View 2: Upload New auth.log ----------
elif view == "Upload New auth.log":
    st.subheader("📤 Upload a New auth.log File")

    if model is None:
        st.error("Model not found (model.pkl). Please run `train.py` first.")
    else:
        uploaded_file = st.file_uploader(
            "Upload an auth.log style file",
            type=["log", "txt"],
            help="Example: /var/log/auth.log exported from a Linux system"
        )

        if uploaded_file is not None:
            content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            lines = content.splitlines()
            st.write(f"Uploaded file with **{len(lines)}** lines.")

            new_df = parse_log_lines(lines)
            if new_df is None or new_df.empty:
                st.error("Could not parse any log lines from the file.")
            else:
                full_df, anomalies, strong_anomalies = compute_anomalies(new_df, model)

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total log lines", len(full_df))
                with col2:
                    st.metric("Detected anomalies", len(anomalies))
                with col3:
                    st.metric("Strong anomalies (top 5%)", len(strong_anomalies))

                st.markdown("### 📁 Sample of Parsed Logs")
                st.dataframe(
                    full_df[["timestamp", "process", "message", "anomaly_score", "anomaly_label"]]
                    .head(50),
                    use_container_width=True,
                    height=400
                )

                st.markdown("### 🚨 Detected Anomalies in Uploaded File")
                st.dataframe(
                    anomalies[["timestamp", "process", "message", "anomaly_score"]]
                    .head(50),
                    use_container_width=True,
                    height=400
                )

                st.markdown("### 🔥 Strong Anomalies in Uploaded File")
                st.dataframe(
                    strong_anomalies[["timestamp", "process", "message", "anomaly_score"]]
                    .head(50),
                    use_container_width=True,
                    height=400
                )
        else:
            st.info("Upload an auth.log file to analyze it with the trained model.")
