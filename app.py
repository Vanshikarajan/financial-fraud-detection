import pandas as pd
import numpy as np
import joblib
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Fraud Detection & Monitoring", layout="wide")


@st.cache_resource
def load_model_artifacts():
    model = joblib.load("fraud_model.pkl")
    config = joblib.load("model_config.pkl")
    return model, config


@st.cache_data
def load_monitoring_log():
    return pd.read_csv("monitoring_log.csv")


model, config = load_model_artifacts()
monitoring_log = load_monitoring_log()

threshold = config["threshold"]
feature_cols = config["feature_cols"]

st.title("Fraud Detection & Model Monitoring")
st.caption("A fraud classifier with a live prediction tool and a production monitoring dashboard.")

tab1, tab2 = st.tabs(["Live Prediction", "Monitoring Dashboard"])

with tab1:
    st.subheader("Score a transaction")
    st.write("Enter transaction details to check if it looks like fraud.")

    step = 400

    col1, col2 = st.columns(2)
    with col1:
        transaction_type = st.selectbox("Transaction Type", ["CASH_OUT", "TRANSFER"])
        amount = st.number_input("Amount", min_value=0.0, value=50000.0)

    with col2:
        oldbalanceOrg = st.number_input("Sender's balance before", min_value=0.0, value=50000.0)
        newbalanceOrig = st.number_input("Sender's balance after", min_value=0.0, value=0.0)
        oldbalanceDest = st.number_input("Receiver's balance before", min_value=0.0, value=0.0)
        newbalanceDest = st.number_input("Receiver's balance after", min_value=0.0, value=50000.0)

    if st.button("Predict", type="primary"):
        balance_diff_orig = oldbalanceOrg - newbalanceOrig
        balance_diff_dest = newbalanceDest - oldbalanceDest
        orig_drained = int((oldbalanceOrg > 0) and (newbalanceOrig == 0))
        type_transfer = int(transaction_type == "TRANSFER")

        row = pd.DataFrame([{
            "step": step,
            "amount": amount,
            "oldbalanceOrg": oldbalanceOrg,
            "newbalanceOrig": newbalanceOrig,
            "oldbalanceDest": oldbalanceDest,
            "newbalanceDest": newbalanceDest,
            "balance_diff_orig": balance_diff_orig,
            "balance_diff_dest": balance_diff_dest,
            "orig_drained": orig_drained,
            "type_TRANSFER": type_transfer,
        }])[feature_cols]

        proba = model.predict_proba(row)[0, 1]
        is_fraud = proba >= threshold

        st.divider()
        c1, c2, c3 = st.columns(3)
        c1.metric("Fraud Probability", f"{proba:.1%}")
        c2.metric("Threshold", f"{threshold:.1%}")
        c3.metric("Prediction", "FRAUD" if is_fraud else "Legitimate")
with tab2:
    st.subheader("Production Monitoring - Simulated Time-Ordered Batches")
    # st.write(
    #     "The model was trained on an early reference window, with its decision "
    #     "threshold calibrated on a held-out validation slice. This dashboard shows "
    #     "how it performs on six sequential batches of later transactions - "
    #     "standing in for production traffic arriving over time."
    # )

    first = monitoring_log.iloc[0]
    latest = monitoring_log.iloc[-1]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Latest batch recall", f"{latest['recall']:.1%}",
              delta=f"{(latest['recall'] - first['recall']):.1%} vs. first batch")
    m2.metric("Latest batch precision", f"{latest['precision']:.1%}",
              delta=f"{(latest['precision'] - first['precision']):.1%} vs. first batch")
    m3.metric("Latest batch PR-AUC", f"{latest['pr_auc']:.3f}")
    m4.metric("Fraud cases (latest batch)", int(latest["n_fraud_actual"]),
              delta=f"{int(latest['n_fraud_actual'] - first['n_fraud_actual'])} vs. first batch")

    st.markdown("#### Precision / Recall / F1 across batches")
    metrics_long = monitoring_log.melt(
        id_vars="batch", value_vars=["precision", "recall", "f1"],
        var_name="metric", value_name="value"
    )
    fig1 = px.line(
        metrics_long, x="batch", y="value", color="metric", markers=True,
        labels={"batch": "Production batch (time-ordered)", "value": "Score"}
    )
    fig1.update_layout(yaxis_range=[0, 1.05])
    st.plotly_chart(fig1, use_container_width=True)

    st.markdown("#### Fraud volume across batches")
    fig2 = px.bar(
        monitoring_log, x="batch", y="n_fraud_actual",
        labels={"batch": "Production batch (time-ordered)", "n_fraud_actual": "Actual Fraud Cases"}
    )
    st.plotly_chart(fig2, use_container_width=True)

    with st.expander("Raw monitoring log"):
        st.dataframe(monitoring_log, use_container_width=True)

    st.info(
        "Finding: precision and recall stayed relatively stable across batches "
        "(no strong evidence of concept drift), but batch 5 shows a sharp increase "
        "in fraud volume (3,400 cases vs. ~120-420 in earlier batches). This is the "
        "kind of signal a real monitoring system should flag as operationally "
        "significant, even when the model's accuracy metrics remain steady."
    )