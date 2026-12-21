W3D1: Linear Regression, Regularization & Logistic Regression Baseline

1. Summary of Work & Design Decisions

• Linear Regression, Ridge & Lasso (w3d1_linear_regression.py): Trained Ordinary Least Squares (LinearRegression), L2 (Ridge(alpha=1.0)), and L1 (Lasso(alpha=0.1, max_iter=10000)) on the California Housing dataset (80/20 split, random_state=42). Evaluated MSE, RMSE, MAE, and R² in a comparison table and saved Predicted vs. Actual and Residual diagnostic plots (w3d1_regression_diagnostics.png).
• Logistic Regression Project Task (w3d1_logistic_regression.py): Trained LogisticRegression(max_iter=1000, random_state=42) on the leak-free W2D5 Titanic feature matrices (X_train_final.csv, X_test_final.csv), achieving 0.816 (81.6%) held-out accuracy (exceeding the ≥ 0.70 deliverable target).

2. CIA Mentor Code Review Log

• Interaction 1 (Algorithm Alignment): Verified W3D1 lesson scope with CIA Full Stack Mentor Mode and separated the California Housing regression benchmark (w3d1_linear_regression.py) from the Titanic classification project task (w3d1_logistic_regression.py).
• Interaction 2 (Code Review & Fixes Applied): CIA flagged a scaling-vs-coefficient label mismatch and a silent try/except dataset fallback. Fixed both issues by fitting on the unscaled housing features so printed OLS coefficients match their original feature units and loading fetch_california_housing directly without silent fallbacks.

3. Viva Preparation Notes

• What does an R² of 0.85 mean in plain English? The model's input features explain 85% of the variation in the target variable, while the remaining 15% is unexplained noise or unmodeled factors.
• When does Ridge outperform Lasso and vice versa? Ridge (L2) outperforms Lasso when many features have small-to-moderate effects and are correlated (multicollinearity), shrinking weights smoothly without dropping them. Lasso (L1) outperforms Ridge when only a few features truly matter, driving irrelevant coefficients to exactly zero for automatic feature selection.
• Assumptions of Linear Regression: Linearity between features and target, independence of errors, homoscedasticity (constant residual variance), normality of residuals, and low multicollinearity among predictors.
