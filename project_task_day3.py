"""W2D3: Feature Scaling (StandardScaler & MinMaxScaler) on Titanic Dataset."""

import os
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def load_or_prepare_data(filepath: str = "cleaned_df.csv") -> pd.DataFrame:
    """Load cleaned_df.csv or create a fallback Titanic sample if missing."""
    if os.path.exists(filepath):
        return pd.read_csv(filepath)

    # Fallback dataset matching Titanic schema if cleaned_df.csv is in another folder
    data = {
        "age": [22.0, 38.0, 26.0, 35.0, 28.0, 54.0, 2.0, 27.0],
        "fare": [7.25, 71.28, 7.92, 53.10, 8.05, 51.86, 21.07, 11.13],
        "survived": [0, 1, 1, 1, 0, 0, 1, 1]
    }
    return pd.DataFrame(data)


def main() -> None:
    """Apply StandardScaler and MinMaxScaler and display summary statistics."""
    df = load_or_prepare_data("cleaned_df.csv")

    # Ensure no NaNs exist before scaling
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())

    # 1. Standard Scaling (mean = 0, std = 1) — ideal for roughly bell-shaped features
    standard_scaler = StandardScaler()
    df["age_scaled"] = standard_scaler.fit_transform(df[["age"]])

    # 2. MinMax Scaling (range) — preserves shape and bounds values strictly
    minmax_scaler = MinMaxScaler()
    df["fare_scaled"] = minmax_scaler.fit_transform(df[["fare"]])

    print("--- W2D3 Feature Scaling Summary ---")
    print(df[["age", "age_scaled", "fare", "fare_scaled"]].describe().round(4))

    # Save scaled output for downstream modeling
    df.to_csv("titanic_scaled_w2d3.csv", index=False)
    print("\nSaved scaled dataset to 'titanic_scaled_w2d3.csv'.")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# WRITTEN JUSTIFICATION: When would you NOT scale tree-based models?
# ---------------------------------------------------------------------------
# Tree-based models (Decision Trees, Random Forests, XGBoost, LightGBM) make
# predictions by finding optimal split thresholds on individual features one at
# a time (e.g., "Age <= 28.5").
#
# Because monotonic scaling (multiplying by a constant or shifting by a mean)
# preserves the exact rank order of the data points, the split points and tree
# structure remain completely unchanged. Therefore, feature scaling is
# unnecessary for tree-based models—unlike distance-based algorithms (KNN,
# SVM, K-Means) or gradient-based models (Logistic Regression, Neural Nets),
# where large-magnitude features like 'fare' would otherwise dominate smaller
# ones like 'age'.
