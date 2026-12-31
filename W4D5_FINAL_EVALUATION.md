# W4D5 Final Evaluation Report — 1M Capstone Model Comparison & Deployment

## 1. Objective & Validation Setup

- **Objective:** Train, compare, validate, serialize, and document a production-ready binary classification pipeline using leakage-free Scikit-Learn workflows.
- **Dataset:** UCI Breast Cancer Wisconsin Diagnostic Dataset (`569` samples, `30` features, binary target: `malignant` vs. `benign`).
- **Validation Strategy:** Stratified 80/20 train-test split (`random_state=42`) plus 5-fold stratified cross-validation (`cross_val_score`), with `StandardScaler` encapsulated inside `Pipeline` to eliminate data leakage.

## 2. Quantitative Metrics Comparison

| Model                                                                     |  Accuracy  | Precision  |   Recall   |  F1-Score  | Test ROC-AUC | 5-Fold CV ROC-AUC |
| :------------------------------------------------------------------------ | :--------: | :--------: | :--------: | :--------: | :----------: | :---------------: |
| **Logistic Regression** (`solver='liblinear'`, `class_weight='balanced'`) | **0.9825** | **0.9861** | **0.9861** | **0.9861** |  **0.9954**  |    **0.9950**     |
| **Random Forest** (`n_estimators=200`, `class_weight='balanced'`)         |   0.9561   |   0.9589   |   0.9722   |   0.9655   |    0.9937    |      0.9912       |

- **Raw Metrics CSV:** `w4d5_final_comparison.csv`
- **Visualizations:** `w4d5_final_metrics_plot.png` (Confusion Matrix & ROC-AUC Comparison)

## 3. Model Selection & Production Artifact

- **Selected Model:** **Logistic Regression** outperformed Random Forest across all test metrics (`Accuracy = 98.25%`, `F1 = 0.9861`, `Test ROC-AUC = 0.9954`) and 5-fold cross-validation (`CV ROC-AUC = 0.9950`).
- **Design Rationale:** On standardized continuous geometric features, regularized linear boundaries generalize with lower variance and faster inference latency than tree ensembles.
- **Serialized Artifact:** Saved end-to-end preprocessing and classifier pipeline to `w4d5_final_model_pipeline.joblib`.
