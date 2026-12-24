W2D4: Train/Test Split, Cross-Validation & Correlation Feature Selection

1. Key Concepts & Design Decisions

• Correlation-Based Feature Selection (|corr| >= 0.05): Computed Pearson correlation against the target (survived) and visualized pairwise relationships in w2d4_correlation_heatmap.png. Dropped weak linear predictors (such as sibsp at -0.035) to reduce noise while retaining stronger predictors (pclass, fare, parch, age).
• Stratified Train/Test Split (80/20): Used train_test_split(..., stratify=y, random_state=42) so the class distribution of survived remains identical across both training and hold-out test sets.
• Preventing Data Leakage during Scaling: Fitted StandardScaler() strictly on X_train (fit_transform) and applied transform to X_test so test-set mean and standard deviation never leak into model training.
• 5-Fold Stratified Cross-Validation: Used StratifiedKFold(n_splits=5, shuffle=True, random_state=42) with cross_val_score to measure model stability (mean accuracy and standard deviation) rather than relying on a single split.

2. Scaler Selection Reference

• StandardScaler: Best for roughly normal features and linear/distance models (LogisticRegression, SVM, KNN).
• MinMaxScaler: Bounds features to [0, 1]; sensitive to outliers.
• RobustScaler: Uses median and IQR; ideal when strong outliers exist (such as skewed income or fare data).

3. CIA Mentor Interaction Log

• Attempted to run CIA Full Stack Mentor review and conceptual Q&A on 18 Dec 2026; widget displayed an API key configuration prompt with no Settings page available on the intern dashboard. Captured screenshot evidence and reported to internship@cynarissolutions.com.
