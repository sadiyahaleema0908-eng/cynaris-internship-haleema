W2D5: Week 2 Project — End-to-End Preprocessing Pipeline

1. Pipeline Architecture & Design Decisions

• Train/Test Split First (80/20, stratify=y): Split raw features X and target y before imputation, encoding, or scaling so test statistics never leak into training transformations.
• ColumnTransformer + Pipelines:
• Numeric features (pclass, age, sibsp, parch, fare): SimpleImputer(strategy="median") followed by StandardScaler(). Median imputation resists skew/outliers better than mean.
• Categorical features (sex, embarked): SimpleImputer(strategy="most_frequent") followed by OneHotEncoder(drop="first", handle_unknown="ignore").
• Verification & Export: Confirmed identical target class ratios across train/test splits, verified zero missing values via assert checks, and exported X_train_final.csv, X_test_final.csv, y_train_final.csv, and y_test_final.csv.

2. Viva Preparation Notes

• What I built today: An end-to-end Scikit-Learn preprocessing pipeline using ColumnTransformer and Pipeline that takes cleaned_df.csv, performs a stratified 80/20 split, imputes, encodes, scales without data leakage, and exports ML-ready feature matrices.
• Hardest part & solution: Ensuring the pipeline handles both raw categorical columns and pre-encoded columns cleanly without shape mismatches; solved by dynamically checking available columns and using get_feature_names_out() to preserve readable column headers in the exported CSVs.
• With one more day: Save the fitted preprocessor object with joblib so new inference data can be transformed identically in production, and attach a baseline classifier inside the full pipeline.
