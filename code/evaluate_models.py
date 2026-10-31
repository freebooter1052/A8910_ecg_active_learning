"""Regenerate the metrics and graphs in results/ from the saved models and test set.

Nothing is retrained: it loads the four active-learning models, the DS2 test set and the
learning curves written by notebooks/model_training.ipynb (results/artifacts/).

Run from anywhere:  python code/evaluate_models.py
Writes:
    results/learning_curves.csv          label-efficiency curves (all models, both strategies)
    results/metrics/classification_report_<model>.csv   per-class precision / recall / F1 on DS2
    results/metrics/summary_metrics.csv  accuracy, macro-F1, per-class recall per model
    results/metrics/confusion_matrix_<model>.csv
    results/figures/learning_curve_<model>.png, learning_curves_all_models.png
    results/figures/confusion_matrices.png, final_accuracy_comparison.png
"""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

ROOT = Path(__file__).resolve().parent.parent
ART = ROOT / "results" / "artifacts"
FIG = ROOT / "results" / "figures"
MET = ROOT / "results" / "metrics"
FIG.mkdir(parents=True, exist_ok=True)
MET.mkdir(parents=True, exist_ok=True)

CLASSES = ["N", "S", "V", "F"]
MODEL_FILES = {
    "Neural Network": "nn_model.pkl",
    "SVM": "svm_model.pkl",
    "Random Forest": "rf_model.pkl",
    "Naive Bayes": "nb_model.pkl",
}
slug = lambda name: name.lower().replace(" ", "_")

X_test = joblib.load(ART / "X_test.pkl")
y_test = np.asarray(joblib.load(ART / "y_test.pkl"))
curves = joblib.load(ART / "learning_curves.pkl")
curves.to_csv(ROOT / "results" / "learning_curves.csv", index=False)

# ------------------------------------------------------------------ metrics
rows, cms = [], {}
for name, fname in MODEL_FILES.items():
    model = joblib.load(ART / fname)
    y_pred = model.predict(X_test)
    rep = classification_report(y_test, y_pred, labels=CLASSES, digits=4, zero_division=0, output_dict=True)
    pd.DataFrame(rep).T.round(4).to_csv(MET / f"classification_report_{slug(name)}.csv")
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)
    cms[name] = cm
    pd.DataFrame(cm, index=[f"true_{c}" for c in CLASSES], columns=[f"pred_{c}" for c in CLASSES]).to_csv(
        MET / f"confusion_matrix_{slug(name)}.csv")
    rows.append({
        "model": name,
        "labels_used": int(curves[curves.model == name].n_labels.max()),
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(y_test, y_pred, average="macro", labels=CLASSES, zero_division=0),
        **{f"recall_{c}": rep[c]["recall"] for c in CLASSES},
        **{f"precision_{c}": rep[c]["precision"] for c in CLASSES},
    })
    print(f"{name}: acc={rows[-1]['accuracy']:.4f} macroF1={rows[-1]['macro_f1']:.4f}")
pd.DataFrame(rows).round(4).to_csv(MET / "summary_metrics.csv", index=False)

# --------------------------------------------------------- active vs random table
final = curves[curves.n_labels == curves.n_labels.max()]
cmp_ = final.pivot(index="model", columns="strategy", values="accuracy")
cmp_["delta_pts"] = (cmp_["Active Learning"] - cmp_["Random Sampling"]) * 100
cmp_.round(4).to_csv(MET / "active_vs_random_accuracy.csv")

# ------------------------------------------------------------------ figures
STYLE = {"Active Learning": ("o-", "#d62728"), "Random Sampling": ("s--", "#7f7f7f")}


def draw_curve(ax, name, metric="accuracy"):
    for strategy, (fmt, color) in STYLE.items():
        h = curves[(curves.model == name) & (curves.strategy == strategy)]
        ax.plot(h.n_labels, h[metric], fmt, ms=3, color=color, label=strategy)
    ax.set_title(name)
    ax.set_xlabel("Number of labels")
    ax.grid(alpha=0.3)


for name in MODEL_FILES:
    fig, ax = plt.subplots(figsize=(6, 3.6))
    draw_curve(ax, name)
    ax.set_ylabel("Test accuracy (DS2)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / f"learning_curve_{slug(name)}.png", dpi=150)
    plt.close(fig)

fig, axes = plt.subplots(2, 4, figsize=(17, 6.4), sharex=True)
for col, name in enumerate(MODEL_FILES):
    for row, metric in enumerate(["accuracy", "macro_f1"]):
        draw_curve(axes[row, col], name, metric)
        axes[row, col].set_ylabel("Test accuracy (DS2)" if metric == "accuracy" else "Macro-F1 (DS2)")
        if row == 0:
            axes[row, col].set_xlabel("")
axes[0, 0].legend()
fig.suptitle("Label-efficiency curves: Active Learning (margin sampling) vs Random Sampling", y=1.0)
fig.tight_layout()
fig.savefig(FIG / "learning_curves_all_models.png", dpi=150)
plt.close(fig)

fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
for ax, (name, cm) in zip(axes, cms.items()):
    norm = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(4), CLASSES)
    ax.set_yticks(range(4), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"{name} (row-normalised)")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
fig.tight_layout()
fig.savefig(FIG / "confusion_matrices.png", dpi=150)
plt.close(fig)

fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(len(cmp_))
ax.bar(x - 0.2, cmp_["Active Learning"], 0.4, color="#d62728", label="Active Learning")
ax.bar(x + 0.2, cmp_["Random Sampling"], 0.4, color="#7f7f7f", label="Random Sampling")
ax.set_xticks(x, cmp_.index)
ax.set_ylabel("DS2 accuracy at 2,000 labels")
ax.set_ylim(0, 1)
ax.grid(axis="y", alpha=0.3)
ax.legend()
fig.tight_layout()
fig.savefig(FIG / "final_accuracy_comparison.png", dpi=150)
plt.close(fig)
print("Wrote metrics to", MET, "and figures to", FIG)
