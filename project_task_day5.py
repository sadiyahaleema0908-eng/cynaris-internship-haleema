"""W2D5: End-to-End Preprocessing Pipeline & Final Feature Matrix Preparation."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessing_pipeline(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric and categorical features."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols),
        ]
    )


def main() -> None:
    # Load dataset
    df = pd.read_csv("cleaned_df.csv")
    target = "survived"

    # Select raw/cleaned features available in cleaned_df.csv
    candidate_numeric = ["pclass", "age", "sibsp", "parch", "fare"]
    candidate_categorical = ["sex", "embarked"]

    numeric_cols = [col for col in candidate_numeric if col in df.columns]
    categorical_cols = [col for col in candidate_categorical if col in df.columns]

    # Fallback if dataset is already encoded (like starter snippet columns)
    if not categorical_cols:
        encoded_cols = [c for c in ["sex_encoded", "embarked_Q", "embarked_S"] if c in df.columns]
        numeric_cols = numeric_cols + encoded_cols

    X = df[numeric_cols + categorical_cols]
    y = df[target]

    # 1. Stratified Train/Test Split BEFORE fitting any transformer (prevents data leakage)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print("\nClass balance (Train):")
    print(y_train.value_counts(normalize=True).round(2))
    print("\nClass balance (Test):")
    print(y_test.value_counts(normalize=True).round(2))

    # 2. Fit preprocessing pipeline ONLY on X_train, then transform X_test
    preprocessor = build_preprocessing_pipeline(numeric_cols, categorical_cols)
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)
    X_test_df = pd.DataFrame(X_test_processed, columns=feature_names, index=X_test.index)

    # 3. Verify zero missing values and export ML-ready datasets
    assert X_train_df.isnull().sum().sum() == 0, "Missing values found in X_train!"
    assert X_test_df.isnull().sum().sum() == 0, "Missing values found in X_test!"

    X_train_df.to_csv("X_train_final.csv", index=False)
    X_test_df.to_csv("X_test_final.csv", index=False)
    y_train.to_csv("y_train_final.csv", index=False)
    y_test.to_csv("y_test_final.csv", index=False)

    print(f"\nFinal ML-ready feature count: {X_train_df.shape[1]}")
    print("Exported: X_train_final.csv, X_test_final.csv, y_train_final.csv, y_test_final.csv")


if __name__ == "__main__":
    main()
