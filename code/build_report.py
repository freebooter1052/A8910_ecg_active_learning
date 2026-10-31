"""Build report/Final_Report.pdf from the results in results/.

Run:  python code/build_report.py      (after code/evaluate_models.py has produced results/)
Every number is read from results/metrics/*.csv or taken from the notebooks' printed output
(Review 1 numbers come from notebooks/review_1_AOCBLS_baseline.ipynb).
"""
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "results" / "figures"
R1 = ROOT / "results" / "review1"
MET = ROOT / "results" / "metrics"
OUT = ROOT / "report" / "Final_Report.pdf"

summary = pd.read_csv(MET / "summary_metrics.csv").set_index("model")
cmp_ = pd.read_csv(MET / "active_vs_random_accuracy.csv").set_index("model")
curves = pd.read_csv(ROOT / "results" / "learning_curves.csv")
macro = curves[curves.n_labels == curves.n_labels.max()].pivot(index="model", columns="strategy", values="macro_f1")

NAVY = colors.HexColor("#1f2a44")
ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["BodyText"], fontName="Times-Roman", fontSize=10.5, leading=14.5,
                      alignment=TA_JUSTIFY, spaceAfter=6)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, textColor=NAVY,
                    spaceBefore=12, spaceAfter=6, keepWithNext=1)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, textColor=NAVY,
                    spaceBefore=8, spaceAfter=4, keepWithNext=1)
cap = ParagraphStyle("cap", parent=body, fontName="Helvetica-Oblique", fontSize=8.5, leading=11,
                     alignment=TA_CENTER, textColor=colors.HexColor("#444444"))
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=2, spaceAfter=2)
ref = ParagraphStyle("ref", parent=body, fontSize=9.5, leading=12.5, leftIndent=14, firstLineIndent=-14)
title = ParagraphStyle("title", parent=h1, fontSize=22, leading=27, alignment=TA_CENTER, spaceAfter=8)
center = ParagraphStyle("center", parent=body, alignment=TA_CENTER)

P = lambda t, s=body: Paragraph(t, s)
B = lambda t: Paragraph(t, bullet, bulletText="•")


def fig(path, width_cm, caption):
    from reportlab.lib.utils import ImageReader
    w, h = ImageReader(str(path)).getSize()
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, Spacer(1, 2), P(caption, cap), Spacer(1, 6)])


def table(rows, widths, header=True, align_first_left=True):
    t = Table(rows, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("FONT", (0, 0), (-1, -1), "Helvetica", 8.5), ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#999999")),
          ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3)]
    if header:
        st += [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
               ("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 8.5)]
    t.setStyle(TableStyle(st))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, "Label-Efficient ECG Arrhythmia Classification - Final Report")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


S = []
# ------------------------------------------------------------------ title page
S += [Spacer(1, 3.5 * cm), P("M.TECH PROJECT - FINAL REPORT", center), Spacer(1, 6),
      P("Label-Efficient ECG Arrhythmia Classification via Active Learning and Incremental Online Learning", title),
      P("Multi-model active learning study on the MIT-BIH Arrhythmia Database, with an interactive dashboard", center),
      Spacer(1, 1.2 * cm),
      table([["Member", "Register No."], ["Christin Jose Biju", "26MAI0055"], ["Ridhin Jayan", "26MAI0059"]],
            [7, 5]),
      Spacer(1, 0.8 * cm), P("<b>Guide:</b> Dr. Sanjiban Sekhar Roy", center),
      P("<b>Assessments:</b> A8, A9 and A10", center),
      P("<b>Base paper:</b> Fan et al., AOCBLS: A novel active and online learning system for ECG arrhythmia "
        "classification with less labeled samples, Knowledge-Based Systems, 2024", center),
      PageBreak()]

# ------------------------------------------------------------------ abstract
S += [P("Abstract", h1),
      P("Continuous ECG monitoring produces about 100,000 heartbeats per patient per day, but every training label "
        "needs a cardiologist, and arrhythmic beats are rare (about 90% of MIT-BIH beats are normal, and fusion beats "
        "are under 1%). This project asks how much labelling can be saved by letting the learner choose which beats "
        "to label. Following the AOCBLS base paper, Review 1 built a streaming two-stage (diversity then uncertainty) "
        "active-learning pipeline with an incremental linear learner; it reached 92.62% overall accuracy on unseen "
        "patients while labelling only 10.9% of the training stream. The final phase compares margin-sampling active "
        "learning with random sampling for four classifiers (neural network, RBF-SVM, random forest, Gaussian naive "
        "Bayes) under an identical 2,000-label budget on the inter-patient DS1/DS2 split. Active learning helped the "
        "SVM (+1.08 accuracy points) and, mainly in early rounds, the neural network (+0.27 points at the end); it made "
        "no difference for the random forest (-0.17 points) and was harmful for naive Bayes (-12.05 points) because its "
        "probabilities are badly calibrated. Minority-class (S, F) sensitivity stays low for every model, which "
        "motivates the planned move to a class-specific broad learning system. A Streamlit dashboard exposes the "
        "four models and the label-efficiency curves."),
      P("<b>Keywords:</b> ECG arrhythmia, active learning, margin sampling, class imbalance, MIT-BIH, label efficiency."),
      P("1. Introduction", h1),
      P("Arrhythmia detection from the electrocardiogram (ECG) is a mature application for machine learning, yet "
        "deployment is limited by annotation cost and by data that arrive as unlabelled, strongly imbalanced streams. "
        "Active learning (AL) reduces annotation cost by iteratively asking an expert (the oracle) to label only the "
        "most informative samples. The goals of this project were:"),
      B("<b>Review 1 (A8):</b> reproduce the AOCBLS streaming pipeline with a linear online learner as a baseline."),
      B("<b>Final phase (A9):</b> replace the baseline with four classifiers and quantify, for each, whether margin-"
        "sampling AL beats random sampling at an equal labelling budget."),
      B("<b>Deployment (A10):</b> deliver an interactive dashboard that lets a user inspect single heartbeats, compare "
        "the four models and view the label-efficiency curves."),
      P("The success criterion was higher DS2 accuracy for AL than for random sampling at an equal budget. We report "
        "where this held and where it did not."),
      P("2. Related Work", h1),
      P("<b>Pasolli and Melgani (2010)</b> proposed three SVM-based AL strategies for ECG beats - margin sampling, "
        "posterior probability and query by committee - and showed that a small, well-chosen training set can "
        "approach the accuracy of a large random one. Our margin-sampling query follows their first strategy. "
        "<b>Chen and Sethi</b> addressed the heavy class imbalance and label noise of ECG data by combining clustering "
        "with active selection (robust active learning). <b>Fan et al. (AOCBLS, 2024)</b> combine a two-stage query "
        "(diversity then uncertainty), an incremental class-specific broad learning system (CBLS) and dynamic class "
        "weights for drifting imbalance; this is our base paper and the target of the future work."),
      P("3. Dataset and Preprocessing", h1),
      P("We use the MIT-BIH Arrhythmia Database (PhysioNet; 48 half-hour two-lead recordings, 360 Hz). Only the MLII "
        "lead is used. Beat annotations are mapped to the four AAMI EC57 classes: <b>N</b> (normal, L, R, e, j), "
        "<b>S</b> (supraventricular ectopic: A, a, J, S), <b>V</b> (ventricular ectopic: V, E) and <b>F</b> (fusion). "
        "Paced records are excluded, and the Q class is ignored. The de Chazal inter-patient split is used so that no "
        "patient appears in both sets: DS1 (22 records) is the labelled-or-pool set and DS2 (22 records) is test only."),
      table([["", "N", "S", "V", "F", "Total"],
             ["DS1 (pool)", "45,844", "944", "3,788", "414", "50,990"],
             ["DS2 (test)", "44,238", "1,837", "3,220", "388", "49,683"]], [3, 2.2, 2, 2, 2, 2.4]),
      P("Table 1. Beats per AAMI class in the final-phase pipeline (from model_training.ipynb).", cap),
      P("Each beat is the 300-sample window centred on the annotated R-peak (150 samples either side, about 0.83 s) and "
        "is min-max normalised independently to [0, 1], which removes patient-specific amplitude and baseline "
        "differences. The Review 1 pipeline used a [R-90, R+210) window with four additional RR-interval features "
        "(304-D standardised vector), giving 50,969 / 49,661 beats."),
      fig(FIG / "example_beats_per_class.png", 15, "Figure 1. One normalised example beat per AAMI class (red line: R-peak)."),
      ]

# ------------------------------------------------------------------ method
S += [P("4. Methodology", h1),
      P("4.1 Review 1: streaming two-stage active learning", h2),
      P("DS1 is split into a stratified seed set (about 1% of beats, at least 10 per class) and an unlabelled stream "
        "processed in 26 chunks of up to 2,000 beats. For each chunk a fixed 10% budget is queried in two stages: "
        "(1) <i>diversity</i> - farthest-first (Euclidean) selection of 600 beats, then (2) <i>uncertainty</i> - the "
        "200 beats with the smallest margin (Breaking-Ties) or highest entropy among them. The oracle reveals the true "
        "labels, dynamic class weights (decayed counts, beta = 0.9, gamma = 0.5, w_max = 20) are updated and an "
        "<font face='Courier'>SGDClassifier</font> (log-loss) is updated with <font face='Courier'>partial_fit</font> "
        "together with a 200-beat replay buffer. Controls: the same loop with random queries, and a fully supervised "
        "model on 100% of DS1."),
      P("4.2 Final phase: multi-model active learning loop", h2),
      P("Every model sees the same pipeline; only the query rule differs."),
      B("<b>Seed set:</b> 100 labelled beats (25 per class), fixed random seed 42."),
      B("<b>Round:</b> train a fresh model on the labelled set, evaluate on DS2, then query 100 new labels; repeat "
        "until the budget of 2,000 labels (19 query rounds)."),
      B("<b>Active learning (margin sampling):</b> score a random 15,000-beat subsample of the unlabelled pool and "
        "select the 100 beats with the smallest margin P(top-1) - P(top-2)."),
      B("<b>Random sampling baseline:</b> same seed set, same round size, uniform draws from the pool."),
      table([["Model", "Configuration"],
             ["Neural network", "MLPClassifier, 1 hidden layer of 100 ReLU units, max_iter = 500"],
             ["SVM", "SVC, RBF kernel, C = 10, gamma = 'scale', probability = True (Platt scaling)"],
             ["Random forest", "100 trees, n_jobs = -1"],
             ["Naive Bayes", "GaussianNB (default smoothing)"]], [3.5, 12.5]),
      P("Table 2. Classifiers used in the final phase (all scikit-learn, random_state = 42).", cap),
      P("4.3 Dashboard", h2),
      P("A Streamlit application (code/app.py) loads the four trained models, the DS2 test set and the stored "
        "learning curves. It has two tabs: <i>Heartbeat Prediction</i> (raw waveform of any DS2 beat, with the true "
        "class and each model's predicted class, confidence and class probabilities) and <i>Label-Efficiency "
        "Curves</i> (accuracy against number of labels for AL and random sampling, per model). No model is retrained "
        "at inference time."),
      ]

# ------------------------------------------------------------------ results
S += [P("5. Results", h1),
      P("5.1 Review 1 baseline (A8)", h2),
      P("On the unseen DS2 patients the two-stage Breaking-Ties learner reached <b>92.62% overall accuracy</b> using "
        "<b>5,561 labels (10.91% of DS1)</b>, slightly above the fully supervised reference trained on all labels "
        "(92.40%). Its G-mean was 0.31, the only non-zero value: random sampling and the fully supervised model "
        "both missed class F entirely (G-mean 0). Sensitivities were N 96.3%, V 90.4%, S 26.3% and F 4.1%. The "
        "two-stage queries enriched the labelled set with rare classes (N share fell from about 90% to 73%)."),
      fig(R1 / "label_efficiency_curve.png", 15.5,
          "Figure 2. Review 1: overall accuracy and G-mean on DS2 against the percentage of DS1 labelled."),
      P("5.2 Active learning vs random sampling (A9)", h2)]

rows = [["Model", "AL accuracy", "Random accuracy", "Delta (pts)", "AL macro-F1", "Random macro-F1"]]
for m in ["SVM", "Neural Network", "Random Forest", "Naive Bayes"]:
    rows.append([m, f"{cmp_.loc[m, 'Active Learning'] * 100:.2f}%", f"{cmp_.loc[m, 'Random Sampling'] * 100:.2f}%",
                 f"{cmp_.loc[m, 'delta_pts']:+.2f}", f"{macro.loc[m, 'Active Learning']:.4f}",
                 f"{macro.loc[m, 'Random Sampling']:.4f}"])
S += [table(rows, [3.2, 2.5, 2.9, 2.2, 2.6, 3.0]),
      P("Table 3. DS2 test accuracy and macro-F1 after the full 2,000-label budget (49,683 test beats).", cap),
      fig(FIG / "learning_curves_all_models.png", 16.5,
          "Figure 3. Label-efficiency curves (top: accuracy, bottom: macro-F1) for all four models."),
      P("5.3 Per-class performance of the active-learning models", h2)]

rows = [["Model", "Acc.", "Macro-F1"] + [f"Recall {c}" for c in "NSVF"] + [f"Prec. {c}" for c in "NSVF"]]
for m in ["SVM", "Neural Network", "Random Forest", "Naive Bayes"]:
    r = summary.loc[m]
    rows.append([m, f"{r.accuracy:.3f}", f"{r.macro_f1:.3f}"] + [f"{r['recall_' + c]:.3f}" for c in "NSVF"] +
                [f"{r['precision_' + c]:.3f}" for c in "NSVF"])
S += [table(rows, [2.7, 1.3, 1.6] + [1.5] * 8),
      P("Table 4. Per-class recall and precision on DS2 for the final active-learning models.", cap),
      fig(FIG / "confusion_matrices.png", 16.5, "Figure 4. Row-normalised confusion matrices on DS2 (counts in brackets)."),
      ]

# ------------------------------------------------------------------ discussion
S += [P("6. Discussion", h1),
      P("<b>SVM (best overall).</b> Margin sampling is the natural query rule for margin-based classifiers: AL ended at "
        f"{cmp_.loc['SVM', 'Active Learning'] * 100:.2f}% against {cmp_.loc['SVM', 'Random Sampling'] * 100:.2f}% for "
        "random sampling, and also had the higher macro-F1. The advantage appeared after about 1,500 labels; earlier, "
        "random sampling was often ahead, so the gain is not uniform."),
      P("<b>Neural network.</b> AL led in most early rounds (up to about 1,000 labels), i.e. it learned faster, but the "
        "curves are noisy and converge by 2,000 labels (+0.27 points; macro-F1 slightly lower than random)."),
      P("<b>Random forest.</b> Accuracy plateaus near 91% after about 500 labels for both strategies, and AL ends "
        "0.17 points below random. Tree votes give coarse probabilities (multiples of 1/100), so margins are poorly "
        "ranked and margin sampling has little to exploit."),
      P("<b>Naive Bayes.</b> AL is worse than random by 12.05 points. Multiplying 300 correlated per-sample "
        "likelihoods saturates the posteriors near 0 and 1, so the margin no longer measures uncertainty and queries "
        "drift to atypical beats; the final model predicts F for most beats (F recall 89%, N recall 16%)."),
      P("<b>Minority classes.</b> Even where overall accuracy is high, S sensitivity is at most 4.1% and F at most "
        "1.3% (naive Bayes reaches 89% F recall only by over-predicting F, with 0.96% precision). With the "
        "inter-patient split, S and F beats of unseen patients look unlike the 25-per-class seed beats, and a "
        "100-hidden-unit MLP or an RBF-SVM trained on 2,000 labels cannot separate them. Accuracy alone therefore "
        "overstates clinical usefulness; macro-F1 stays between 0.22 and 0.43."),
      P("<b>Limitations.</b> All curves come from a single random seed and a single seed set; differences of about one "
        "percentage point (SVM +1.08, NN +0.27, RF -0.17) are comparable to the round-to-round fluctuation visible in "
        "Figure 3 and should be confirmed with repeated runs. Only margin sampling was tested in the final phase, "
        "and the query pool is a 15,000-beat subsample per round."),
      P("7. Interactive Dashboard", h1),
      P("Figure 5 shows the three views of the Streamlit dashboard. It can be launched with "
        "<font face='Courier'>streamlit run code/app.py</font> from the repository root."),
      fig(FIG / "dashboard_live_ecg_view.png", 11, "Figure 5a. Live ECG view of a selected DS2 beat."),
      fig(FIG / "dashboard_model_comparison.png", 11, "Figure 5b. True class vs predictions of the four models."),
      fig(FIG / "dashboard_learning_curves.png", 9, "Figure 5c. Label-efficiency curve viewer with model selector."),
      P("8. Conclusion and Future Work", h1),
      P("Active learning is model-dependent: it helped the SVM, gave early gains for the neural network, was neutral for "
        "the random forest and harmful for naive Bayes. It requires classifiers that produce calibrated, "
        "well-ranked probabilities. Label quality matters more than label quantity, but none of the models solved "
        "the S and F minority classes under the inter-patient protocol."),
      P("Future work follows the base paper: (1) replace the classifiers with an incremental class-specific broad "
        "learning system (random feature and enhancement nodes, ridge outputs, pseudo-inverse updates); (2) stream "
        "patient by patient to measure and adapt to concept drift; (3) ablate the diversity and uncertainty stages, "
        "the query ratio and the dynamic class weights; (4) report AAMI-standard sensitivity and positive "
        "predictivity per class for a head-to-head comparison with the base paper; and (5) repeat experiments over "
        "several seeds with confidence intervals."),
      P("9. Reproducibility", h1),
      P("Environment: <font face='Courier'>pip install -r requirements.txt</font>. Data: download the MIT-BIH database "
        "with <font face='Courier'>python code/download_data.py</font> (from within notebooks/). Training: run "
        "notebooks/model_training.ipynb. Metrics and figures: "
        "<font face='Courier'>python code/evaluate_models.py</font>. This report: "
        "<font face='Courier'>python code/build_report.py</font>."),
      P("References", h1)]
for r in [
    "[1] W. Fan, W. Yang, T. Chen, Y. Guo, Y. Wang, \"AOCBLS: A novel active and online learning system for ECG "
    "arrhythmia classification with less labeled samples,\" Knowledge-Based Systems, 2024.",
    "[2] E. Pasolli and F. Melgani, \"Active learning methods for electrocardiographic signal classification,\" "
    "IEEE Trans. Inf. Technol. Biomed., vol. 14, no. 6, pp. 1405-1416, Nov. 2010.",
    "[3] X. Chen and S. Sethi, \"Robust active learning for electrocardiographic signal classification,\" SAS Institute Inc.",
    "[4] G. B. Moody and R. G. Mark, \"The impact of the MIT-BIH Arrhythmia Database,\" IEEE Eng. Med. Biol. Mag., "
    "vol. 20, no. 3, pp. 45-50, 2001. Data: PhysioNet, https://physionet.org/content/mitdb/1.0.0/",
    "[5] P. de Chazal, M. O'Dwyer, R. B. Reilly, \"Automatic classification of heartbeats using ECG morphology and "
    "heartbeat interval features,\" IEEE Trans. Biomed. Eng., vol. 51, no. 7, pp. 1196-1206, 2004.",
    "[6] AAMI, \"Testing and reporting performance results of cardiac rhythm and ST segment measurement algorithms,\" "
    "ANSI/AAMI EC57, 1998.",
    "[7] F. Pedregosa et al., \"Scikit-learn: Machine learning in Python,\" J. Mach. Learn. Res., vol. 12, 2011."]:
    S.append(P(r, ref))

OUT.parent.mkdir(parents=True, exist_ok=True)
SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=2 * cm, bottomMargin=2 * cm,
                  title="Label-Efficient ECG Arrhythmia Classification - Final Report",
                  author="Christin Jose Biju; Ridhin Jayan").build(S, onFirstPage=lambda c, d: None, onLaterPages=footer)
print("Wrote", OUT)
