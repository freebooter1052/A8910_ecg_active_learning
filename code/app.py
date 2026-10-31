"""ECG Arrhythmia Classification - Streamlit dashboard.

Loads the models and test data produced by model_training.ipynb.
Launch with:  streamlit run app.py
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="ECG Arrhythmia Classifier", layout="wide")

CLASSES = ["N", "S", "V", "F"]
CLASS_NAMES = {
    "N": "Normal",
    "S": "Supraventricular ectopic",
    "V": "Ventricular ectopic",
    "F": "Fusion",
}
MODEL_FILES = {
    "Neural Network": "nn_model.pkl",
    "SVM": "svm_model.pkl",
    "Random Forest": "rf_model.pkl",
    "Naive Bayes": "nb_model.pkl",
}
FS = 360  # MIT-BIH sampling rate (Hz)

# Models / test data live in results/artifacts (created by notebooks/model_training.ipynb);
# fall back to the current directory if the notebook was run in place.
_ARTIFACTS = Path(__file__).resolve().parent.parent / "results" / "artifacts"
ARTIFACT_DIR = _ARTIFACTS if _ARTIFACTS.is_dir() else Path(".")


@st.cache_resource
def load_models():
    return {name: joblib.load(ARTIFACT_DIR / path) for name, path in MODEL_FILES.items()}


@st.cache_data
def load_data():
    X_test = joblib.load(ARTIFACT_DIR / "X_test.pkl")
    y_test = np.asarray(joblib.load(ARTIFACT_DIR / "y_test.pkl"))
    raw_test = joblib.load(ARTIFACT_DIR / "raw_test.pkl")
    curves = joblib.load(ARTIFACT_DIR / "learning_curves.pkl")
    return X_test, y_test, raw_test, curves


required = list(MODEL_FILES.values()) + ["X_test.pkl", "y_test.pkl", "raw_test.pkl", "learning_curves.pkl"]
missing = [f for f in required if not (ARTIFACT_DIR / f).exists()]
if missing:
    st.error(f"Missing files: {', '.join(missing)}. Run model_training.ipynb first.")
    st.stop()

models = load_models()
X_test, y_test, raw_test, curves = load_data()

st.title("ECG Arrhythmia Classification (MIT-BIH, AAMI classes)")
st.caption(f"Test set: {len(y_test):,} heartbeats from DS2 patients · models trained with active learning")

tab_pred, tab_al = st.tabs(["Heartbeat Prediction", "Active Learning: Label-Efficiency Curves"])

# ------------------------------------------------------------------ tab 1
with tab_pred:
    with st.sidebar:
        st.header("Select a heartbeat")
        cls_filter = st.selectbox(
            "Show beats of true class",
            ["All"] + CLASSES,
            format_func=lambda c: c if c == "All" else f"{c} ({CLASS_NAMES[c]})",
        )
        candidates = np.arange(len(y_test)) if cls_filter == "All" else np.where(y_test == cls_filter)[0]
        pos = st.number_input(
            f"Beat number (0 to {len(candidates) - 1})",
            min_value=0, max_value=len(candidates) - 1, value=0, step=1,
        )
        idx = int(candidates[pos])
        st.write(f"Test-set index: **{idx}**")

    true_cls = y_test[idx]
    beat = raw_test[idx]
    t_ms = (np.arange(len(beat)) - len(beat) // 2) / FS * 1000

    fig = go.Figure(go.Scatter(x=t_ms, y=beat, mode="lines", line=dict(color="#1f77b4", width=2)))
    fig.add_vline(x=0, line_dash="dot", line_color="#d62728", annotation_text="R-peak")
    fig.update_layout(
        height=350, margin=dict(l=10, r=10, t=40, b=10),
        title=f"Raw ECG waveform, beat #{idx}",
        xaxis_title="Time relative to R-peak (ms)", yaxis_title="Amplitude (mV)",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("True class vs. model predictions")
    x = X_test[idx : idx + 1]
    cols = st.columns(5)
    cols[0].metric("True Class", true_cls, CLASS_NAMES[true_cls], delta_color="off")
    rows = []
    for col, (name, model) in zip(cols[1:], models.items()):
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0]
        conf = proba[list(model.classes_).index(pred)]
        correct = pred == true_cls
        col.metric(name, pred, f"{'Correct' if correct else 'Wrong'} · {conf:.0%} conf.",
                   delta_color="normal" if correct else "inverse")
        rows.append({"Model": name, "Prediction": pred, "Correct": "Yes" if correct else "No",
                     **{f"P({c})": proba[list(model.classes_).index(c)] for c in CLASSES}})

    st.dataframe(
        pd.DataFrame(rows).style.format({f"P({c})": "{:.3f}" for c in CLASSES}),
        hide_index=True, width="stretch",
    )

# ------------------------------------------------------------------ tab 2
with tab_al:
    model_name = st.selectbox("Model", list(MODEL_FILES))
    data = curves[curves["model"] == model_name]
    chart = data.pivot(index="n_labels", columns="strategy", values="accuracy")

    fig2 = go.Figure()
    styles = {"Active Learning": dict(color="#d62728", width=3),
              "Random Sampling": dict(color="#7f7f7f", width=2, dash="dash")}
    for strategy in ["Active Learning", "Random Sampling"]:
        fig2.add_trace(go.Scatter(x=chart.index, y=chart[strategy], mode="lines+markers",
                                  name=strategy, line=styles[strategy]))
    fig2.update_layout(
        height=420, margin=dict(l=10, r=10, t=40, b=10),
        title=f"{model_name}: accuracy on DS2 test set vs. number of labels",
        xaxis_title="Number of labels", yaxis_title="Accuracy",
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(fig2, width="stretch")

    final = chart.iloc[-1]
    c1, c2, c3 = st.columns(3)
    c1.metric("Labels used (budget)", f"{int(chart.index[-1]):,}")
    c2.metric("Active Learning accuracy", f"{final['Active Learning']:.2%}")
    c3.metric("Random Sampling accuracy", f"{final['Random Sampling']:.2%}",
              f"{final['Random Sampling'] - final['Active Learning']:+.2%} vs AL", delta_color="off")

    st.markdown(
        "**Active Learning** uses margin sampling: each round, the beats whose top-2 predicted "
        "class probabilities are closest (the most uncertain ones) are sent to the expert for labelling. "
        "**Random Sampling** labels randomly chosen beats. Both start from the same 100-beat seed set."
    )
    with st.expander("Raw learning-curve data"):
        st.dataframe(data.reset_index(drop=True), hide_index=True, width="stretch")
