# Label-Efficient ECG Arrhythmia Classification via Active Learning

## Course Details
- Course: ML & Applications Lab
- Programme: M.Tech Computer Science and Engineering( AI-ML)
- Assessment: A8, A9 and A10
- Faculty: Dr. Sanjiban S Roy

## Group Members and Contribution (mandatory – all members)
| # | Name | Register Number | Contribution (what this member did) |
|---|------|-----------------|-------------------------------------|
| 1 | Christin Jose Biju | 26MAI0055 | Review 1 segmentation, diversity + uncertainty query, and baseline implementation (`review_1_AOCBLS_baseline.ipynb`); Review 2 SVM and neural-network active-learning experiments. |
| 2 | Ridhin Jayan | 26MAI0059 | Literature study of the AOCBLS base paper; Review 1 dynamic class weights, SGD online learner, presentation, and analysis of the Review 1 results; Review 2 random-forest and naive-Bayes active-learning experiments; Streamlit dashboard (`code/app.py`); evaluation scripts, final report and Final Review presentation. |

Both members worked together on the problem formulation, the discussion of results and the presentations.

## Problem Statement
Beat-level ECG labels need a cardiologist, and arrhythmic beats are rare (about 90% of MIT-BIH beats are normal, fusion beats are under 1%). This project studies how few labels are needed when the model chooses which beats to label (active learning), and compares margin-sampling active learning with random sampling for four classifiers under the same labelling budget.

## Dataset
- Name and source/link: MIT-BIH Arrhythmia Database (PhysioNet), <https://physionet.org/content/mitdb/1.0.0/>. Not included in the repository (about 100 MB); see *How to Run* for the download script.
- Size: 48 half-hour two-lead recordings at 360 Hz. Using the MLII lead and the AAMI classes N, S, V, F with the inter-patient de Chazal split: DS1 (22 records, 50,990 beats) as the labelling pool, DS2 (22 records, 49,683 beats) as the test set.

## Model / Method
- **Review 1 (A8):** streaming two-stage active learning following the AOCBLS paper (Fan et al., Knowledge-Based Systems, 2024): diversity (farthest-first) then uncertainty (Breaking-Ties / entropy) per 2,000-beat chunk, dynamic class weights, replay buffer, `SGDClassifier` with `partial_fit`.
- **Final phase (A9):** Active learning (margin sampling) vs random sampling for a neural network (MLP), RBF-SVM, random forest and Gaussian naive Bayes; 100-beat seed set, 100 labels per round, 2,000-label budget, scikit-learn, seed 42.
- **Deployment (A10):** Streamlit dashboard with per-beat predictions of all four models and label-efficiency curves.

## Folder Structure
- code/ – all Python files
  - `app.py` Streamlit dashboard; `app_mock_backup.py` earlier prototype on simulated data
  - `download_data.py` downloads MIT-BIH; `evaluate_models.py` regenerates metrics and graphs; `build_report.py` rebuilds the report
- notebooks/ – Jupyter notebooks
  - `ecg_project.ipynb` data exploration and SVM / NN baselines
  - `review_1_AOCBLS_baseline.ipynb` Review 1 pipeline (A8)
  - `model_training.ipynb` final-phase multi-model active learning (A9)
- results/ – outputs, graphs, metrics
  - `metrics/` reports and confusion matrices, `figures/` graphs and dashboard screenshots, `review1/` Review 1 outputs, `artifacts/` trained models (.pkl), DS2 test set and learning curves used by the dashboard
- report/ – final report (PDF) and slides
  - `Final_Report.pdf`, `Review1_Presentation.pptx/.pdf`, `Final_Review_Presentation.pptx/.pdf`

## How to Run
1. `pip install -r requirements.txt` (the saved models need scikit-learn 1.9.0 and pandas 3.x)
2. Dashboard: `streamlit run code/app.py`
3. Re-create metrics and graphs (no retraining): `python code/evaluate_models.py`
4. Re-train the models: download the data with `cd notebooks && python ../code/download_data.py`, then run `notebooks/model_training.ipynb` from `notebooks/` (it writes the `.pkl` files there; copy them to `results/artifacts/` for the dashboard).
5. Re-build the report: `python code/build_report.py`

## Results
DS2 test accuracy (49,683 unseen beats) at the full 2,000-label budget, single seed:

| Model | Active learning | Random sampling | Delta (pts) | Macro-F1 (AL) |
|-------|-----------------|-----------------|-------------|---------------|
| SVM (RBF) | 90.43% | 89.35% | +1.08 | 0.426 |
| Neural network (MLP) | 81.89% | 81.62% | +0.27 | 0.375 |
| Random forest | 90.91% | 91.08% | -0.17 | 0.416 |
| Naive Bayes | 19.19% | 31.24% | -12.05 | 0.220 |

Review 1 baseline: 92.62% accuracy on DS2 with 10.9% of DS1 labelled (G-mean 0.31). Active learning helps margin-based models (SVM) and is harmful for naive Bayes because of uncalibrated probabilities. Minority-class (S, F) recall stays low for every model; differences of about 1 point need repeated runs to confirm. Details in `report/Final_Report.pdf`.

## References
1. W. Fan, W. Yang, T. Chen, Y. Guo, Y. Wang, "AOCBLS: A novel active and online learning system for ECG arrhythmia classification with less labeled samples," Knowledge-Based Systems, 2024.
2. E. Pasolli and F. Melgani, "Active learning methods for electrocardiographic signal classification," IEEE Trans. Inf. Technol. Biomed., vol. 14, no. 6, 2010.
3. X. Chen and S. Sethi, "Robust active learning for electrocardiographic signal classification," SAS Institute Inc.
4. G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., 2001.
5. P. de Chazal et al., "Automatic classification of heartbeats using ECG morphology and heartbeat interval features," IEEE Trans. Biomed. Eng., 2004.
