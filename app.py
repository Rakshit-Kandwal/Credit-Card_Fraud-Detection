import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="Credit Card Fraud Detection", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(HERE / "fraud_model.pkl")


bundle = load_model()
metrics = json.loads((HERE / "metrics.json").read_text())

st.title("Credit Card Fraud Detection")
st.write(f"Model: **{metrics['model']}**. Scores below are from unseen test data.")
a, b, c = st.columns(3)
a.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
b.metric("Precision", f"{metrics['precision']:.1%}")
c.metric("Recall", f"{metrics['recall']:.1%}")

upload = st.file_uploader("Upload a CSV with Time, V1 to V28 and Amount", type="csv")
use_sample = st.checkbox("Or try the sample data (fraud is over-represented)")
threshold = st.slider("Fraud threshold", 0.0, 1.0, float(bundle["threshold"]), 0.01)

source = upload or (HERE / "sample_transactions.csv" if use_sample else None)
if source is None:
    st.stop()

try:
    data = pd.read_csv(source)
    missing = [col for col in bundle["features"] if col not in data.columns]
    if missing:
        st.error(f"Missing columns: {', '.join(missing)}")
        st.stop()
    proba = bundle["model"].predict_proba(data[bundle["features"]])[:, 1]
except ValueError as err:
    st.error(f"Could not score this file: {err}")
    st.stop()

data.insert(0, "Fraud probability", proba)
data.insert(1, "Flagged", proba >= threshold)

x, y = st.columns(2)
x.metric("Transactions", f"{len(data):,}")
y.metric("Flagged as fraud", f"{int(data['Flagged'].sum()):,}")
st.dataframe(data.sort_values("Fraud probability", ascending=False).head(500))
st.download_button("Download all results", data.to_csv(index=False),
                   "predictions.csv", "text/csv")
