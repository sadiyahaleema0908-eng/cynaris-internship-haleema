W4D2 — Model Evaluation Report

1. Project Overview

• Objective: Evaluate supervised classification models under the bias-variance tradeoff, apply systematic hyperparameter tuning (GridSearchCV and RandomizedSearchCV), and select the best-performing model for deployment.
• Tech Stack: Python, NumPy, Pandas, Scikit-Learn.

2. Dataset Description

• Dataset: Scikit-Learn Wine Dataset (178 samples, 13 numerical physicochemical features, 3 target cultivars).
• Validation Strategy: 80/20 stratified train-test split (random_state=42) with 5-fold cross-validation (cv=5) during hyperparameter search. Feature scaling (StandardScaler) is encapsulated inside a Scikit-Learn Pipeline so statistics are learned strictly on training folds without data leakage.

3. Models Trained

1. Decision Tree (Baseline): Unregularised baseline (random_state=42) demonstrating high-variance overfitting (1.0000 training accuracy dropping to 0.9444 test accuracy).
1. Logistic Regression (GridSearchCV): L2-regularised linear classifier wrapped with StandardScaler inside a Pipeline, tuned exhaustively across C values [0.01, 0.1, 1.0, 10.0, 100.0].
1. Random Forest (RandomizedSearchCV): Ensemble classifier tuned over 15 sampled parameter combinations across n_estimators, max_depth, min_samples_split, min_samples_leaf, and max_features to constrain individual tree variance.

1. Results Table

Model Train Accuracy Test Accuracy Precision Recall F1 AUC
Decision Tree (Baseline)
1.0000 0.9444 0.9514 0.9444 0.9450 0.9545
Logistic Regression (GridSearch)
0.9930 1.0000 1.0000 1.0000 1.0000 1.0000
Random Forest (RandomizedSearch)
1.0000 1.0000 1.0000 1.0000 1.0000 1.0000

4. Results TableExport to Sheets

5. Best Model Recommendation

• Recommended Model: Logistic Regression (GridSearchCV)
• Justification:
• Generalisation & Bias-Variance Balance: Both tuned models achieved 1.0000 on test Accuracy, Precision, Recall, F1, and ROC-AUC, while the unpruned Decision Tree overfit (1.0000 train vs. 0.9444 test). Logistic Regression achieved 0.9930 training accuracy alongside 1.0000 test performance, showing no memorisation of training noise.
• Simplicity & Production Efficiency: When a regularised linear model and a multi-tree ensemble tie on test metrics, Logistic Regression is preferred for faster inference latency, lower memory footprint, deterministic coefficients, and simpler deployment.

6. Limitations & Next Steps

• Limitations: The Wine dataset has 178 samples (36 test rows), meaning a 1.0000 test score reflects strong separability on a small split rather than guaranteed zero error on unseen distributions.
• Next Steps:
• Run nested cross-validation (cross_val_score wrapping GridSearchCV) to measure variance across multiple outer test folds.
• Export the winning Pipeline using joblib and log feature coefficients for model interpretability.
