"""Label-Efficient ECG Arrhythmia Classification - Streamlit dashboard.

Runs entirely on simulated (mock) data so it works without the MIT-BIH files.
Launch with:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Label-Efficient ECG", page_icon="ðŸ«€", layout="wide")

CLASSES = ["N", "S", "V", "F"]
COLORS = {"N": "#1f77b4", "S": "#ff7f0e", "V": "#d62728", "F": "#2ca02c"}
NATURAL_MIX = np.array([0.90, 0.03, 0.06, 0.01])
STRATEGIES = ["Random Sampling", "Margin (Breaking-Ties)", "Entropy"]
# (asymptotic G-mean, learning rate, queried-mix enrichment toward rare classes)
STRAT_PARAMS = {
    "Random Sampling": (0.90, 6.0, 0.0),
    "Margin (Breaking-Ties)": (0.965, 22.0, 1.0),
    "Entropy": (0.955, 18.0, 0.85),
}
QUERIED_MIX = {
    "Random Sampling": NATURAL_MIX,
    "Margin (Breaking-Ties)": np.array([0.35, 0.22, 0.30, 0.13]),
    "Entropy": np.array([0.42, 0.20, 0.27, 0.11]),
}


# ----------------------------------------------------------------- data (mock)
@st.cache_data
def make_ecg(record: str, seconds: int = 10, fs: int = 360):
    """Synthetic ECG strip: sum of Gaussians for P, QRS, T waves plus noise."""
    seed = int(record)
    rng = np.random.default_rng(seed)
    n = seconds * fs
    t = np.arange(n) / fs
    hr = 60 + (seed % 7) * 6 + rng.uniform(-3, 3)  # bpm, differs per record
    rr = 60.0 / hr
    peaks = []
    x = 0.4
    while x < seconds - 0.2:
        peaks.append(x)
        x += rr * rng.normal(1, 0.05)
    peaks = np.array(peaks)

    def g(c, a, w):
        return a * np.exp(-((t - c) ** 2) / (2 * w**2))

    sig = np.zeros(n)
    for p in peaks:
        sig += g(p - 0.18, 0.12, 0.025) - g(p - 0.03, 0.12, 0.010)
        sig += g(p, 1.1, 0.012) - g(p + 0.03, 0.22, 0.010)
        sig += g(p + 0.25, 0.30, 0.045)
    sig += 0.05 * np.sin(2 * np.pi * 0.3 * t) + rng.normal(0, 0.02, n)
    return t, sig, peaks


@st.cache_data
def make_tsne(n_per_class: int = 350, seed: int = 7):
    """Mock t-SNE embedding: four heavily overlapping clusters."""
    rng = np.random.default_rng(seed)
    centers = {"N": (0.0, 0.0), "S": (1.3, 0.9), "V": (-1.0, 1.2), "F": (0.4, -1.2)}
    spread = {"N": 2.0, "S": 1.5, "V": 1.5, "F": 1.2}
    rows = []
    for c in CLASSES:
        n = n_per_class * 2 if c == "N" else n_per_class
        pts = rng.normal(centers[c], spread[c], size=(n, 2))
        rows.append(pd.DataFrame({"x": pts[:, 0], "y": pts[:, 1], "class": c}))
    return pd.concat(rows, ignore_index=True)


def gmean_curve(strategy: str, pct):
    gmax, k, _ = STRAT_PARAMS[strategy]
    pct = np.asarray(pct, dtype=float)
    return 0.45 + (gmax - 0.45) * (1 - np.exp(-k * pct / 100.0))


@st.cache_data
def label_efficiency(strategy: str):
    pct = np.arange(1, 101)
    rng = np.random.default_rng(3)
    noise = rng.normal(0, 0.004, len(pct))
    out = {}
    for s in {strategy, "Random Sampling"}:
        out[s] = np.clip(gmean_curve(s, pct) + noise * (1 if s == strategy else -1), 0, 1)
    return pct, out


@st.cache_data
def class_report(strategy: str, budget: int):
    g = float(gmean_curve(strategy, budget))
    base = {"N": 0.985, "S": 0.62, "V": 0.74, "F": 0.50}
    rows = {}
    for c, b in base.items():
        sens = b + (g - 0.80) * (1.0 if c == "N" else 1.6)
        rows[c] = float(np.clip(sens, 0.05, 0.995))
    acc = float(np.dot(NATURAL_MIX, [rows[c] for c in CLASSES]))
    df = pd.DataFrame(
        {
            "Class": CLASSES,
            "Sensitivity": [rows[c] for c in CLASSES],
            "Precision": [float(np.clip(rows[c] - 0.04 + (0.03 if c == "N" else 0), 0, 1)) for c in CLASSES],
        }
    )
    df["F1"] = 2 * df["Precision"] * df["Sensitivity"] / (df["Precision"] + df["Sensitivity"])
    df.loc[len(df)] = ["Overall Accuracy", acc, acc, acc]
    df.loc[len(df)] = ["G-mean", g, np.nan, np.nan]
    return df


# ----------------------------------------------------------------------- state
def reset_stream():
    st.session_state.chunks = 0
    st.session_state.streamed = 0
    st.session_state.queried = 0
    st.session_state.mix = np.zeros(4)
    st.session_state.prev = None
    st.session_state.history = []


if "chunks" not in st.session_state:
    reset_stream()

# --------------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("âš™ï¸ Pipeline Controls")
    budget = st.slider("Query Budget (%)", 1, 100, 10)
    strategy = st.selectbox("Query Strategy", STRATEGIES)
    chunk_size = st.number_input("Chunk Size (beats)", min_value=100, max_value=20000, value=2000, step=100)
    buffer_size = st.number_input("Replay Buffer (samples)", min_value=0, max_value=5000, value=200, step=50)
    if st.button("ðŸ”„ Reset simulation", width="stretch"):
        reset_stream()
        st.rerun()

cfg = (budget, strategy, int(chunk_size), int(buffer_size))
if st.session_state.get("cfg") != cfg:
    st.session_state.cfg = cfg
    reset_stream()

st.title("ðŸ«€ Label-Efficient ECG Arrhythmia Classification")
st.caption("Active learning on streaming MIT-BIH beats Â· classes N, S, V, F Â· simulated data")

tab1, tab2, tab3 = st.tabs(["ðŸ“Š Data Exploration", "ðŸŒŠ Streaming Simulation", "ðŸŽ¯ Model Evaluation"])

# ------------------------------------------------------------------------ tab 1
with tab1:
    record = st.selectbox("Patient record", ["100", "101", "106", "119", "200", "208", "214", "233"], index=0)
    st.markdown(
        "**10-second ECG strip.** The red markers are detected R-peaks (the QRS complex); "
        "the gaps between them (RR intervals) are a key feature for classifying beats."
    )
    t, sig, peaks = make_ecg(record)
    idx = np.clip(np.searchsorted(t, peaks), 0, len(t) - 1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t, y=sig, mode="lines", name="ECG", line=dict(color="#1f77b4", width=1.5)))
    fig.add_trace(go.Scatter(x=t[idx], y=sig[idx], mode="markers", name="R-peak",
                             marker=dict(color="#d62728", size=9, symbol="triangle-down")))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Time (s)", yaxis_title="Amplitude (mV)",
                      legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig, width="stretch")

    st.markdown(
        "**t-SNE of beat features.** Each dot is one heartbeat projected to 2-D. "
        "The classes overlap heavily, so no straight line can separate them. "
        "This is why a linear classifier struggles and why choosing *informative* beats to label matters."
    )
    df = make_tsne()
    fig2 = go.Figure()
    for c in CLASSES:
        d = df[df["class"] == c]
        fig2.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers", name=c,
                                  marker=dict(color=COLORS[c], size=5, opacity=0.6)))
    fig2.update_layout(height=450, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="t-SNE 1", yaxis_title="t-SNE 2")
    st.plotly_chart(fig2, width="stretch")

# ------------------------------------------------------------------------ tab 2
with tab2:
    st.markdown(
        "Beats arrive in chunks. For each chunk the model queries the expert for labels on the most "
        f"informative beats (**{strategy}**) until the **{budget}%** budget is used."
    )
    if st.button("ðŸš€ Process Next Chunk", type="primary", width="stretch"):
        rng = np.random.default_rng(1000 + st.session_state.chunks)
        n = int(chunk_size)
        total_budget = budget / 100.0
        want = int(round(n * total_budget))
        mix = QUERIED_MIX[strategy]
        # budget enrichment: low budgets are spent more selectively on rare classes
        counts = rng.multinomial(want, mix / mix.sum())
        st.session_state.prev = (st.session_state.streamed, st.session_state.queried, st.session_state.history[-1] if st.session_state.history else 0.0)
        st.session_state.chunks += 1
        st.session_state.streamed += n
        st.session_state.queried += want
        st.session_state.mix = st.session_state.mix + counts
        pct = 100 * st.session_state.queried / st.session_state.streamed
        # G-mean improves with each chunk (more labelled data, replay buffer helps retain knowledge)
        progress = 1 - np.exp(-0.35 * st.session_state.chunks)
        buf_bonus = 0.01 * min(buffer_size, 1000) / 1000
        g = 0.55 + (float(gmean_curve(strategy, budget)) + buf_bonus - 0.55) * progress
        g += rng.normal(0, 0.003)
        st.session_state.history.append(float(np.clip(g, 0, 0.995)))

    s, q = st.session_state.streamed, st.session_state.queried
    g_now = st.session_state.history[-1] if st.session_state.history else 0.0
    prev = st.session_state.prev
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Beats Streamed", f"{s:,}", delta=f"+{s - prev[0]:,}" if prev else None)
    c2.metric("Labels Queried (budget used)", f"{q:,}  ({100 * q / s:.1f}%)" if s else "0",
              delta=f"+{q - prev[1]:,}" if prev else None)
    c3.metric("Current G-mean", f"{g_now:.3f}",
              delta=f"{g_now - prev[2]:+.3f}" if prev else None)

    st.markdown(
        "**Class mix: natural stream vs. queried labels.** Natural data is ~90% normal (N). "
        "Active learning deliberately queries more of the rare, hard classes (S, V, F), "
        "giving the classifier far more useful examples per label."
    )
    if st.session_state.mix.sum() > 0:
        qmix = st.session_state.mix / st.session_state.mix.sum()
    else:
        qmix = QUERIED_MIX[strategy]
    fig3 = go.Figure()
    for i, c in enumerate(CLASSES):
        fig3.add_trace(go.Bar(name=c, x=["Natural stream", "Queried by AL"],
                              y=[NATURAL_MIX[i] * 100, qmix[i] * 100],
                              marker_color=COLORS[c]))
    fig3.update_layout(barmode="stack", height=380, yaxis_title="Share of beats (%)",
                       margin=dict(l=10, r=10, t=10, b=10))
    st.plotly_chart(fig3, width="stretch")
    if not s:
        st.info("Press **Process Next Chunk** to start streaming (queried mix shown is the expected one).")

# ------------------------------------------------------------------------ tab 3
with tab3:
    st.markdown(
        f"**Label-efficiency curve.** G-mean (geometric mean of per-class sensitivities, robust to class "
        f"imbalance) versus the share of beats labelled. **{strategy}** is compared with a random baseline; "
        "the dotted line marks your current budget."
    )
    pct, curves = label_efficiency(strategy)
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(x=pct, y=curves["Random Sampling"], name="Random baseline",
                              line=dict(color="#7f7f7f", dash="dash")))
    if strategy != "Random Sampling":
        fig4.add_trace(go.Scatter(x=pct, y=curves[strategy], name=strategy, line=dict(color="#d62728", width=3)))
    fig4.add_vline(x=budget, line_dash="dot", line_color="#555")
    fig4.update_layout(height=400, xaxis_title="Labels queried (%)", yaxis_title="G-mean",
                       yaxis_range=[0.4, 1.0], margin=dict(l=10, r=10, t=10, b=10),
                       legend=dict(orientation="h", y=1.1))
    st.plotly_chart(fig4, width="stretch")

    st.markdown(f"**Classification report** at a {budget}% query budget (simulated).")
    rep = class_report(strategy, budget)

    def shade(col):
        out = []
        for v in col:
            if pd.isna(v):
                out.append("")
            else:
                a = max(0.0, min(1.0, (v - 0.4) / 0.6))
                out.append(f"background-color: rgba(44,160,44,{0.12 + 0.5 * a:.2f})")
        return out

    styled = (rep.style
              .format({"Sensitivity": "{:.1%}", "Precision": "{:.1%}", "F1": "{:.1%}"}, na_rep="â€“")
              .apply(shade, subset=["Sensitivity", "Precision", "F1"])
              .hide(axis="index"))
    st.dataframe(styled, width="stretch", hide_index=True)

