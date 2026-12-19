"""W2D4: Train/Test Split, Cross-Validation, and Correlation Feature Selection."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import StandardScaler



def run_feature_selection(df: pd.DataFrame, target: str = "survived") -> pd.DataFrame:
    """Plot correlation heatmap and drop features with |corr| < 0.05 with target."""
    numerics = df.select_dtypes(include="number")
    corr_matrix = numerics.corr()

    # 1. Correlation with target
    corr_with_target = corr_matrix[target].sort_values(ascending=False)
    print("--- Correlation with Target ---")
    print(corr_with_target)

    # 2. Save & display heatmap
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("W2D4 Numeric Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig("w2d4_correlation_heatmap.png", dpi=150)
    plt.close()

    # 3. Drop features with abs(corr) < 0.05 with target
    selected_cols = corr_with_target[corr_with_target.abs() >= 0.05].index.tolist()
    print(f"\nSelected features (|corr| >= 0.05): {selected_cols}")
    return numerics[selected_cols]


def run_split_and_cv(df_selected: pd.DataFrame, target: str = "survived") -> None:
    """Perform stratified train/test split, scaling without leakage, and 5-fold CV."""
    X = df_selected.drop(columns=[target])
    y = df_selected[target]

    # Train/Test Split (80/20 stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain shape: {X_train.shape} | Test shape: {X_test.shape}")

    # Fit scaler ONLY on X_train to prevent data leakage
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Model training & test evaluation
    model = LogisticRegression(random_state=42, max_iter=500)
    model.fit(X_train_scaled, y_train)
    test_acc = model.score(X_test_scaled, y_test)
    print(f"Hold-out Test Accuracy: {test_acc:.4f}")

    # 5-Fold Stratified Cross-Validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=skf, scoring="accuracy")
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")


def main() -> None:
    # Load dataset (falls back to synthetic Titanic-like data if cleaned_df.csv is missing)
    try:
        df = pd.read_csv("cleaned_df.csv")
    except FileNotFoundError:
        np.random.seed(42)
        n = 200
        df = pd.DataFrame({
            "pclass": np.random.choice([1, 2, 3], n),
            "age": np.random.normal(30, 12, n).clip(1, 80),
            "fare": np.random.exponential(35, n),
            "sibsp": np.random.randint(0, 4, n),
            "random_noise": np.random.randn(n),
            "survived": np.random.choice([0, 1], n, p=[0.62, 0.38]),
        })

    df_selected = run_feature_selection(df, target="survived")
    run_split_and_cv(df_selected, target="survived")


if __name__ == "__main__":
    main()
