import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    accuracy_score
)
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Train, evaluate, and compare Logistic Regression and Decision Tree classifiers."""
    # 1. Load dataset
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target)

    print(f"Dataset Loaded: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class Distribution:\n{y.value_counts(normalize=True).round(3)}\n")

    # 2. Train-test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # 3. Feature Scaling (fit on train only to prevent data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Initialize Models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(max_depth=5, random_state=42)
    }

    results = []
    print("=" * 55)

    for name, model in models.items():
        print(f"\nModel: {name}")
        model.fit(X_train_scaled, y_train)

        # 5. Predictions & Probabilities
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_prob)

        results.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "ROC-AUC": round(roc_auc, 4)
        })

        print(f"Accuracy: {acc:.4f} | ROC-AUC: {roc_auc:.4f}")
        print("Confusion Matrix:")
        print(confusion_matrix(y_test, y_pred))
        print("\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=data.target_names))
        print("=" * 55)

    # 6. Side-by-Side Comparison Table
    comparison_df = pd.DataFrame(results)
    print("\n=== Model Comparison Summary ===")
    print(comparison_df.to_string(index=False))


if __name__ == "__main__":
    main()
