import os
import sys
import torch
import pandas as pd
import streamlit as st
import plotly.express as px
import requests
import time 
# project root import
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dashboard.metrics_data import model_results

st.set_page_config(
    page_title="Federated Fraud Detection Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# STYLING
# -----------------------------
st.markdown(
    """
    <style>
    .main {
        padding-top: 1rem;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.05);
        border: 1px solid rgba(255,255,255,0.08);
        padding: 14px;
        border-radius: 16px;
        box-shadow: 0 4px 14px rgba(0,0,0,0.12);
    }

    div[data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
    }

    .risk-box {
        padding: 14px 18px;
        border-radius: 14px;
        font-weight: 600;
        text-align: center;
        font-size: 18px;
        margin-top: 8px;
        margin-bottom: 8px;
    }

    .risk-low {
        background-color: rgba(165, 180, 252, 0.15);
        border: 1px solid rgba(165, 180, 252, 0.35);
        color: #A5B4FC;
    }

    .risk-medium {
        background-color: rgba(129, 140, 248, 0.15);
        border: 1px solid rgba(129, 140, 248, 0.35);
        color: #818CF8;
    }

    .risk-high {
        background-color: rgba(99, 102, 241, 0.15);
        border: 1px solid rgba(99, 102, 241, 0.35);
        color: #6366F1;
    }

    .section-note {
        background: rgba(99, 102, 241, 0.08);
        border-left: 4px solid #6366F1;
        padding: 12px 14px;
        border-radius: 10px;
        margin: 8px 0 16px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# CONSTANTS
# -----------------------------
MODEL_COLORS = {
    "Centralized": "#4F46E5",
    "FedAvg": "#6366F1",
    "FedProx": "#A5B4FC",
}

THRESHOLD_RESULTS = pd.DataFrame(
    {
        "Threshold": [0.3, 0.5, 0.7, 0.9],
        "Accuracy": [0.9955, 0.9959, 0.9962, 0.9965],
        "Precision": [0.2598, 0.2810, 0.2976, 0.3150],
        "Recall": [0.8776, 0.8776, 0.8776, 0.8776],
        "F1 Score": [0.4009, 0.4257, 0.4444, 0.4636],
    }
)

TN = 56842
FP = 122
FN = 14
TP = 100

API_URL = "http://127.0.0.1:5000/predict"

# -----------------------------
# LOAD TEST DATA
# -----------------------------
@st.cache_data
def load_test_data():
    df = pd.read_csv("data/test_data.csv")
    for col in ["Time", "Unnamed: 0"]:
        if col in df.columns:
            df = df.drop(columns=[col])
    return df


test_df = load_test_data()
if "live_log" not in st.session_state:
    st.session_state.live_log = []

if "live_alerts" not in st.session_state:
    st.session_state.live_alerts = []

df_metrics = pd.DataFrame(model_results).T
best_f1_model = df_metrics["F1 Score"].idxmax()
best_precision_model = df_metrics["Precision"].idxmax()
best_accuracy_model = df_metrics["Accuracy"].idxmax()

best_threshold_row = THRESHOLD_RESULTS.loc[THRESHOLD_RESULTS["F1 Score"].idxmax()]
best_threshold = float(best_threshold_row["Threshold"])

# -----------------------------
# SIDEBAR
# -----------------------------
st.sidebar.title("Dashboard Navigation")
st.sidebar.markdown(
    """
    - Overview
    - Threshold Analysis
    - Real-Time Prediction
    - Final Insights
    """
)

st.sidebar.info(
    "Best deployed model: FedAvg\n\n"
    f"Best threshold: {best_threshold:.1f}\n\n"
    "Reason: highest F1-score with better precision-recall balance."
)

# -----------------------------
# TITLE
# -----------------------------
st.title("💳 Federated Fraud Detection Dashboard")
st.markdown(
    "A dashboard for comparing **Centralized**, **FedAvg**, and **FedProx** fraud-detection models on unseen test data."
)

st.markdown(
    """
    <div class="section-note">
    This dashboard focuses on the metrics that actually matter for fraud detection:
    <b>precision, recall, F1-score, threshold tuning, real-time prediction, and confusion matrix analysis</b>.
    </div>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# KPI CARDS
# -----------------------------
st.subheader("Key Highlights")
c1, c2, c3, c4 = st.columns(4)

with c1:
    st.metric("Best Model (F1)", best_f1_model, f"{df_metrics.loc[best_f1_model, 'F1 Score']:.4f}")

with c2:
    st.metric("Best Threshold", f"{best_threshold:.1f}", f"F1 = {best_threshold_row['F1 Score']:.4f}")

with c3:
    st.metric("Best Precision Model", best_precision_model, f"{df_metrics.loc[best_precision_model, 'Precision']:.4f}")

with c4:
    st.metric("Best Accuracy Model", best_accuracy_model, f"{df_metrics.loc[best_accuracy_model, 'Accuracy']:.4f}")

# -----------------------------
# TABS
# -----------------------------
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Overview", "📈 Threshold Analysis", "⚡ Real-Time Prediction", "🧠 Final Insights"]
)

# =============================
# TAB 1: OVERVIEW
# =============================
with tab1:
    st.subheader("Project Summary")
    with st.expander("Open Summary", expanded=True):
        st.write(
            """
            - **Problem:** Detect fraudulent credit-card transactions using Federated Learning.
            - **Models Compared:** Centralized, FedAvg, FedProx
            - **Best Federated Strategy:** **FedAvg**
            - **Final Decision Threshold:** **0.9**
            - **Why FedAvg won:** It achieved the best balance between precision and recall and the highest F1-score.
            - **Why FedProx underperformed:** Client distributions were not different enough for proximal regularization to help.
            - **Real-Time Extension:** A Flask API serves fraud predictions for live transaction simulation.
            """
        )

    st.subheader("Why Federated Learning?")
    st.write(
        """
        - Raw transaction data stays on each client side
        - Only model weights are shared with the server
        - Server aggregates updates instead of collecting private financial data
        - This preserves privacy while enabling collaborative model training
        """
    )

    
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        metric_choice = st.selectbox(
            "Choose metric",
            ["Accuracy", "Precision", "Recall", "F1 Score"],
            key="metric_choice_main",
        )

        bar_df = df_metrics.reset_index()
        bar_df.columns = ["Model", "Accuracy", "Precision", "Recall", "F1 Score"]

        fig_bar = px.bar(
            bar_df,
            x="Model",
            y=metric_choice,
            color="Model",
            text=metric_choice,
            color_discrete_map=MODEL_COLORS,
            title=f"{metric_choice} Comparison Across Models",
        )

        fig_bar.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            marker_line_width=0,
            opacity=0.9,
            width=0.38,
        )

        fig_bar.update_layout(
            height=380,
            showlegend=False,
            template="plotly_dark",
            title_x=0.22,
            xaxis_title="Model",
            yaxis_title=metric_choice,
            yaxis=dict(range=[0, max(bar_df[metric_choice]) + 0.08]),
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=60, b=20),
        )

        st.plotly_chart(fig_bar, use_container_width=True)

    with chart_col2:
        st.markdown("### Best Model Breakdown")

        best_row = df_metrics.loc[best_f1_model]
        best_model_df = pd.DataFrame({
            "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
            "Score": [
                best_row["Accuracy"],
                best_row["Precision"],
                best_row["Recall"],
                best_row["F1 Score"]
            ]
        })

        fig_best = px.bar(
            best_model_df,
            x="Metric",
            y="Score",
            text="Score",
            color="Metric",
            color_discrete_sequence=[
                "#4F46E5",
                "#6366F1",
                "#818CF8",
                "#A5B4FC",
            ],
            title=f"{best_f1_model} Metric Breakdown"
        )

        fig_best.update_traces(
            texttemplate="%{text:.3f}",
            textposition="outside",
            marker_line_width=0,
            width=0.38
        )

        fig_best.update_layout(
            height=380,
            template="plotly_dark",
            showlegend=False,
            title_x=0.22,
            yaxis=dict(range=[0, 1.05]),
            xaxis_title="Metric",
            yaxis_title="Score",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            margin=dict(l=20, r=20, t=60, b=20)
        )

        st.plotly_chart(fig_best, use_container_width=True)

# =============================
# TAB 2: THRESHOLD ANALYSIS
# =============================
with tab2:
    st.subheader("Threshold Tuning Analysis")
    st.markdown(
        "This section shows how the decision threshold affects **precision**, **recall**, and **F1-score**."
    )

    st.dataframe(THRESHOLD_RESULTS, use_container_width=True)

    threshold_long = THRESHOLD_RESULTS.melt(
        id_vars="Threshold",
        value_vars=["Precision", "Recall", "F1 Score"],
        var_name="Metric",
        value_name="Score",
    )

    fig_line = px.line(
        threshold_long,
        x="Threshold",
        y="Score",
        color="Metric",
        markers=True,
        line_shape="spline",
        title="Threshold vs Precision / Recall / F1",
        color_discrete_map={
            "Precision": "#818CF8",
            "Recall": "#A5B4FC",
            "F1 Score": "#6366F1",
        },
    )

    fig_line.update_traces(line=dict(width=4), marker=dict(size=10))

    fig_line.update_layout(
        height=450,
        template="plotly_dark",
        title_x=0.25,
        xaxis_title="Threshold",
        yaxis_title="Score",
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=60, b=20),
    )

    st.plotly_chart(fig_line, use_container_width=True)

    st.success(
        f"Threshold **{best_threshold:.1f}** was selected because it achieved the highest F1-score "
        f"({best_threshold_row['F1 Score']:.4f}) while keeping recall strong."
    )

# =============================
# TAB 3: REAL-TIME PREDICTION
# =============================
with tab3:
    st.subheader("Live Transaction Stream")
    st.markdown(
        "This simulates a real-time transaction monitoring system using unseen test transactions sent to the deployed fraud-detection API."
    )

    stream_col1, stream_col2 = st.columns([1, 1])

    with stream_col1:
        stream_type = st.radio(
            "Choose stream type",
            ["Mixed Stream", "Normal-Only Stream", "Fraud-Only Stream"],
            horizontal=True,
        )

    with stream_col2:
        num_transactions = st.selectbox(
            "Number of transactions to stream",
            [5, 10, 15],
            index=0
        )

    speed = st.slider("Stream delay (seconds)", 1, 5, 2)

    control_col1, control_col2 = st.columns(2)

    with control_col1:
        start_stream = st.button("▶ Start Live Stream")

    with control_col2:
        clear_logs = st.button("🗑 Clear Logs")

    if clear_logs:
        st.session_state.live_log = []
        st.session_state.live_alerts = []
        st.success("Logs cleared.")

    
    latest_placeholder = st.empty()
    alert_placeholder = st.empty()
    log_placeholder = st.empty()

    if start_stream:
        for i in range(num_transactions):
            if stream_type == "Mixed Stream":
                sample_df = test_df.sample(1)
            elif stream_type == "Normal-Only Stream":
                sample_df = test_df[test_df["Class"] == 0].sample(1)
            else:
                sample_df = test_df[test_df["Class"] == 1].sample(1)

            sample_row = sample_df.iloc[0]
            actual_class = "Fraud" if int(sample_row["Class"]) == 1 else "Normal"

            try:
                features = sample_df.drop(columns=["Class"]).values.tolist()[0]

                response = requests.post(
                    API_URL,
                    json={"features": features},
                    timeout=10
                )

                if response.status_code == 200:
                    result = response.json()

                    prob = result.get("probability", 0.0)
                    pred = result.get("prediction", "Unknown")
                    risk = result.get("risk_level", "Unknown")

                    # store transaction log
                    log_entry = {
                        "Transaction No.": i + 1,
                        "Actual Class": actual_class,
                        "Predicted Class": pred,
                        "Fraud Probability": round(prob, 4),
                        "Risk Level": risk,
                    }

                    st.session_state.live_log.insert(0, log_entry)

                    if pred == "Fraud":
                        st.session_state.live_alerts.insert(0, {
                            "Transaction No.": i + 1,
                            "Fraud Probability": round(prob, 4),
                            "Risk Level": risk,
                        })
                    # fraud alert counters
                    total_streamed = len(st.session_state.live_log)
                    total_alerts = len(st.session_state.live_alerts)
                    high_risk_alerts = sum(1 for item in st.session_state.live_alerts if item["Risk Level"] == "High Risk")
                    alert_rate = (total_alerts / total_streamed * 100) if total_streamed > 0 else 0

                                        # latest transaction panel
                    with latest_placeholder.container():
                        st.markdown("### Latest Transaction Result")
                        c1, c2, c3, c4 = st.columns(4)

                        with c1:
                            st.metric("Transaction No.", i + 1)

                        with c2:
                            st.metric("Actual Class", actual_class)

                        with c3:
                            st.metric("Predicted Class", pred)

                        with c4:
                            st.metric("Fraud Probability", f"{prob:.4f}")

                        if risk == "High Risk":
                            st.markdown(
                                '<div class="risk-box risk-high">🚨 High Risk Transaction</div>',
                                unsafe_allow_html=True,
                            )
                        elif risk == "Medium Risk":
                            st.markdown(
                                '<div class="risk-box risk-medium">⚠️ Medium Risk Transaction</div>',
                                unsafe_allow_html=True,
                            )
                        else:
                            st.markdown(
                                '<div class="risk-box risk-low">✅ Low Risk Transaction</div>',
                                unsafe_allow_html=True,
                            )

                    # alerts section
                    with alert_placeholder.container():
                        st.markdown("### 🚨 Fraud Alerts Log")
                        if st.session_state.live_alerts:
                            st.dataframe(
                                pd.DataFrame(st.session_state.live_alerts[:5]),
                                use_container_width=True
                            )
                        else:
                            st.info("No fraud alerts yet.")

                    # live stream log
                    with log_placeholder.container():
                        st.markdown("### 📡 Live Transaction Log")
                        st.dataframe(
                            pd.DataFrame(st.session_state.live_log[:10]),
                            use_container_width=True
                        )

                else:
                    st.error(f"API error: {response.text}")

            except requests.exceptions.ConnectionError:
                st.error("Flask API is not running. Start `api.py` first.")
                break
            except Exception as e:
                st.error(f"Unexpected error: {e}")
                break

            time.sleep(speed)
    # show logs even when stream is not running
    if st.session_state.live_log:
        total_streamed = len(st.session_state.live_log)
        total_alerts = len(st.session_state.live_alerts)
        high_risk_alerts = sum(1 for item in st.session_state.live_alerts if item["Risk Level"] == "High Risk")
        alert_rate = (total_alerts / total_streamed * 100) if total_streamed > 0 else 0

        st.markdown("### 📊 Current Fraud Monitoring Counters")
        ec1, ec2, ec3, ec4 = st.columns(4)

        with ec1:
            st.metric("Total Streamed", total_streamed)

        with ec2:
            st.metric("Fraud Alerts", total_alerts)

        with ec3:
            st.metric("High Risk Alerts", high_risk_alerts)

        with ec4:
            st.metric("Alert Rate %", f"{alert_rate:.2f}%")

    # -----------------------------
    # DOWNLOAD SECTION
    # -----------------------------
       # -----------------------------
# DOWNLOAD SECTION
# -----------------------------
        st.markdown("### ⬇ Download Logs")

        full_log_df = pd.DataFrame(st.session_state.live_log)

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
            label="Download Full Transaction Log",
            data=full_log_df.to_csv(index=False),
            file_name="full_transaction_log.csv",
            mime="text/csv"
    )

        with d2:
            if st.session_state.live_alerts:
             fraud_log_df = pd.DataFrame(st.session_state.live_alerts)
             st.download_button(
                label="Download Fraud Alerts Log",
                data=fraud_log_df.to_csv(index=False),
                 file_name="fraud_alerts_log.csv",
                 mime="text/csv"
        )
    else:
        st.info("No fraud alerts log available.")

        
# =============================
# TAB 4: FINAL INSIGHTS
# =============================
with tab4:
    st.subheader("Confusion Matrix Summary")
    st.markdown("This shows how the final FedAvg model classified unseen test transactions.")

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.metric("True Negatives", f"{TN:,}")
    with m2:
        st.metric("False Positives", f"{FP:,}")
    with m3:
        st.metric("False Negatives", f"{FN:,}")
    with m4:
        st.metric("True Positives", f"{TP:,}")

    cm_df = pd.DataFrame(
        [[TN, FP], [FN, TP]],
        index=["Actual Normal", "Actual Fraud"],
        columns=["Predicted Normal", "Predicted Fraud"]
    )

    import numpy as np
    cm_log = np.log1p(cm_df)

    fig_cm = px.imshow(
        cm_log,
        text_auto=False,
        color_continuous_scale=[
            [0.0, "#020617"],
            [0.15, "#0F172A"],
            [0.30, "#1E3A8A"],
            [0.55, "#2563EB"],
            [0.75, "#3B82F6"],
            [1.0, "#93C5FD"],
        ],
        aspect="equal",
        title="2×2 Confusion Matrix"
    )

    fig_cm.update_traces(
        text=cm_df.values,
        texttemplate="%{text}",
        textfont=dict(size=18, color="white")
    )

    fig_cm.update_layout(
        height=360,
        width=520,
        template="plotly_dark",
        title_x=0.34,
        xaxis_title="Predicted Label",
        yaxis_title="Actual Label",
        coloraxis_showscale=False,
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=20, r=20, t=60, b=20)
    )

    st.plotly_chart(fig_cm, use_container_width=True)

    st.markdown("### What these values mean")
    st.write(
        f"""
        - **True Negatives (TN = {TN:,})**: normal transactions correctly classified as normal  
        - **False Positives (FP = {FP:,})**: normal transactions wrongly flagged as fraud  
        - **False Negatives (FN = {FN:,})**: fraud transactions missed by the model  
        - **True Positives (TP = {TP:,})**: fraud transactions correctly detected  
        """
    )

    st.subheader("Final Interpretation")
    st.write(
        """
        - **FedAvg** achieved the best overall balance between precision and recall.
        - **FedProx** was implemented and tested, but it performed worse because the client distributions were not heterogeneous enough to benefit from the proximal term.
        - **Centralized learning** remained competitive, but **FedAvg** achieved the best F1-score.
        - **Threshold 0.9** gave the strongest balance and was chosen as the final deployed threshold.
        - The Flask API enables real-time fraud prediction using the final global federated model.
        - This project shows that federated learning can preserve privacy while maintaining strong fraud-detection performance.
        """
    )

    st.subheader("Key Takeaways")
    t1, t2, t3 = st.columns(3)

    with t1:
        st.info("**Best Strategy:** FedAvg\n\nHighest F1-score among all tested models.")

    with t2:
        st.info("**Best Threshold:** 0.9\n\nBest balance of precision and recall.")

    with t3:
        st.info("**Core Insight:** FL can match or outperform centralized learning while preserving privacy.")