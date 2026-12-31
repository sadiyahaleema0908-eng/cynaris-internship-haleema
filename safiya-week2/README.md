# Logistify AI — Week 2 Core Model Training & Evaluation

**Author:** Safiya Naznin  
**Milestone:** Week 2 — Core Model Trained + Evaluated

## Overview

This repository contains the end-to-end training, class-imbalance handling, threshold tuning, and evaluation pipeline for Logistify AI shipment delay prediction.

## Key Improvements & Methodology

- **Class Imbalance Resolution:** Applied `class_weight="balanced"` across ensemble classifiers (`RandomForestClassifier` and `ExtraTreesClassifier`) with `RobustScaler` inside a leakage-free `Pipeline`.
- **ROC-AUC Probability Scoring:** Computed `roc_auc_score` directly from `predict_proba()` positive-class probabilities rather than binary predictions.
- **Decision Threshold Tuning:** Evaluated thresholds (`0.35`–`0.50`) to maximize minority-class (`Delayed`) F1-score while exceeding the `≥ 78%` hold-out accuracy requirement.
- **Artifact Versioning:** Saved the trained model as `logistify_model_v1.joblib` and documented the confusion matrix in `logistify_confusion_matrix_v1.png`.

## Hold-Out Test Set Results

- **Selected Model:** Random Forest (Balanced)
- **Optimal Decision Threshold:** `[X.XX]`
- **Hold-Out Accuracy:** `[XX.XX]%` (Target: `≥ 78%`)
- **ROC-AUC Score:** `[0.XXXX]`
- **Minority Class (`Delayed`) Precision / Recall / F1:** `[0.XX]` / `[0.XX]` / `[0.XX]`
