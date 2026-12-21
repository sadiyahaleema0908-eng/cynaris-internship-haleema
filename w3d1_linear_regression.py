"""W3D1: Linear Regression, Regularization (Ridge & Lasso), and Residual Analysis."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split


def evaluate_regression_models(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series, y_test: pd.Series):
    """Train LinearRegression, Ridge, and Lasso and return comparison metrics."""
    models = {
        "LinearRegression (OLS)": LinearRegression(),
        "Ridge (alpha=1.0)": Ridge(alpha=1.0, random_state=42),
        "Lasso (alpha=0.1)": Lasso(alpha=0.1, max_iter=10000, random_state=42),
    }
    results = []
    ols_preds = None
    ols_model = None

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if "OLS" in name:
            ols_preds = y_pred
            ols_model = model

        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": name,
            "MSE": round(mse, 4),
            "RMSE": round(rmse, 4),
            "MAE": round(mae, 4),
            "R2": round(r2, 4),
        })

    return pd.DataFrame(results), ols_model, ols_preds


def plot_diagnostics(y_test: pd.Series, y_pred: np.ndarray, filename: str = "w3d1_regression_diagnostics.png") -> None:
    """Plot Predicted vs Actual and Residuals charts."""
    residuals = y_test - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Predicted vs Actual
    axes[0].scatter(y_test, y_pred, alpha=0.2, color="steelblue", edgecolors="none")
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    axes[0].plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
    axes[0].set_title("Predicted vs Actual Values (OLS)")
    axes[0].set_xlabel("Actual")
    axes[0].set_ylabel("Predicted")

    # Plot 2: Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.2, color="darkorange", edgecolors="none")
    axes[1].axhline(0, color="red", linestyle="--", lw=2)
    axes[1].set_title("Residuals vs Predicted Values")
    axes[1].set_xlabel("Predicted")
    axes[1].set_ylabel("Residuals (Actual - Predicted)")

    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()


def main() -> None:
    housing = fetch_california_housing(as_frame=True)
    X, y = housing.data, housing.target

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    results_df, ols_model, ols_preds = evaluate_regression_models(X_train, X_test, y_train, y_test)

    print("--- OLS Model Coefficients (Original Scale) ---")
    for feat, coef in zip(X.columns, ols_model.coef_):
        print(f"{feat:15s}: {coef:.4f}")
    print(f"Intercept      : {ols_model.intercept_:.4f}\n")

    print("--- Model Comparison Table ---")
    print(results_df.to_string(index=False))

    plot_diagnostics(y_test, ols_preds)
    print("\nSaved diagnostic plot: w3d1_regression_diagnostics.png")


if __name__ == "__main__":
    main()
