"""
W3D3: Decision Trees & Random Forests — Feature Importance & Model Comparison.

Trains and visualizes a pruned Decision Tree, fits a Random Forest classifier
to extract feature importances, and benchmarks test accuracy against
Logistic Regression using the preprocessed Titanic dataset.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


def load_data(filepath: str = "cleaned_df.csv"):
    """Load preprocessed dataset, encode any remaining categoricals, and split."""
    df = pd.read_csv(filepath)
    print("Loaded columns:", df.columns.tolist())

    # Identify target column (handles 'survived' or 'Survived')
    target_col = "survived" if "survived" in df.columns else "Survived"

    # Drop target and any non-feature ID/text columns if still present
    drop_cols = [target_col, "name", "ticket", "cabin", "passengerid", "PassengerId", "Name", "Ticket", "Cabin"]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[target_col]

    # One-hot encode any remaining string/categorical columns automatically
    X = pd.get_dummies(X, drop_first=True)

    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_and_visualize_tree(X_train, X_test, y_train, y_test):
    """Compare unpruned vs. pruned Decision Tree and save tree visualization."""
    dt_unpruned = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)
    dt_tuned = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_leaf=5, random_state=42
    ).fit(X_train, y_train)

    print("=== Decision Tree Overfitting Check ===")
    print(f"Unpruned DT — Train: {dt_unpruned.score(X_train, y_train):.3f} | Test: {dt_unpruned.score(X_test, y_test):.3f}")
    print(f"Tuned DT    — Train: {dt_tuned.score(X_train, y_train):.3f} | Test: {dt_tuned.score(X_test, y_test):.3f}\n")

    plt.figure(figsize=(16, 8))
    plot_tree(
        dt_tuned,
        feature_names=list(X_train.columns),
        class_names=["Did Not Survive", "Survived"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Tuned Decision Tree (Gini, max_depth=4, min_samples_leaf=5)")
    plt.tight_layout()
    plt.savefig("w3d3_decision_tree.png", dpi=150)
    plt.show()

    return dt_tuned


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest, plot feature importances, and return test accuracy."""
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)
    rf_acc = accuracy_score(y_test, y_pred)

    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("=== Random Forest Feature Importances ===")
    print(importances.round(4).to_string())
    print("\n=== Random Forest Classification Report ===")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(8, 5))
    importances.plot(kind="bar", color="#2a9d8f", edgecolor="black")
    plt.title("Random Forest Feature Importances (Titanic Dataset)")
    plt.ylabel("Mean Decrease in Impurity")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("w3d3_rf_feature_importance.png", dpi=150)
    plt.show()

    return rf_acc


def benchmark_logistic_regression(X_train, X_test, y_train, y_test):
    """Scale features properly (fit on train only) and evaluate Logistic Regression."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    return accuracy_score(y_test, lr.predict(X_test_scaled))


def main():
    X_train, X_test, y_train, y_test = load_data("cleaned_df.csv")

    dt_tuned = train_and_visualize_tree(X_train, X_test, y_train, y_test)
    dt_acc = accuracy_score(y_test, dt_tuned.predict(X_test))

    rf_acc = train_random_forest(X_train, X_test, y_train, y_test)
    lr_acc = benchmark_logistic_regression(X_train, X_test, y_train, y_test)

    summary = pd.DataFrame({
        "Model": ["Logistic Regression (Scaled)", "Tuned Decision Tree (Depth 4)", "Random Forest (100 Trees)"],
        "Test Accuracy": [round(lr_acc, 4), round(dt_acc, 4), round(rf_acc, 4)],
    })
    print("=== Final Model Accuracy Comparison ===")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
"""
W3D3: Decision Trees & Random Forests — Feature Importance & Model Comparison.

Trains and visualizes a pruned Decision Tree, fits a Random Forest classifier
to extract feature importances, and benchmarks Accuracy & F1-Score against
Logistic Regression using the preprocessed Titanic dataset.
"""

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


def load_data(filepath: str = "cleaned_df.csv"):
    """Load preprocessed dataset, encode any remaining categoricals, and split."""
    df = pd.read_csv(filepath)
    target_col = "survived" if "survived" in df.columns else "Survived"

    drop_cols = [
        target_col, "name", "ticket", "cabin",
        "passengerid", "PassengerId", "Name", "Ticket", "Cabin",
    ]
    X = df.drop(columns=[c for c in drop_cols if c in df.columns])
    y = df[target_col]

    # One-hot encode any remaining categorical columns cleanly
    X = pd.get_dummies(X, drop_first=True)
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_and_visualize_tree(X_train, X_test, y_train, y_test):
    """Compare unpruned vs. pruned Decision Tree and save visualization."""
    dt_unpruned = DecisionTreeClassifier(random_state=42).fit(X_train, y_train)

    # Pre-pruning hyperparameters chosen to balance bias-variance and prevent overfitting
    dt_tuned = DecisionTreeClassifier(
        criterion="gini", max_depth=4, min_samples_leaf=5, random_state=42
    ).fit(X_train, y_train)

    print("=== Decision Tree Overfitting Check ===")
    print(f"Unpruned DT — Train: {dt_unpruned.score(X_train, y_train):.3f} | Test: {dt_unpruned.score(X_test, y_test):.3f}")
    print(f"Tuned DT    — Train: {dt_tuned.score(X_train, y_train):.3f} | Test: {dt_tuned.score(X_test, y_test):.3f}\n")

    plt.figure(figsize=(16, 8))
    plot_tree(
        dt_tuned,
        feature_names=list(X_train.columns),
        class_names=["Did Not Survive", "Survived"],
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Tuned Decision Tree (Gini, max_depth=4, min_samples_leaf=5)")
    plt.tight_layout()
    plt.savefig("w3d3_decision_tree.png", dpi=150)
    plt.close()

    y_pred = dt_tuned.predict(X_test)
    return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred), dt_tuned


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest, save feature importance plot, and return metrics."""
    rf = RandomForestClassifier(n_estimators=100, max_depth=6, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    rf_acc = accuracy_score(y_test, y_pred)
    rf_f1 = f1_score(y_test, y_pred)

    # Mean Decrease in Impurity (MDI) feature importances
    importances = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    print("=== Random Forest Feature Importances ===")
    print(importances.round(4).to_string())
    print("\n=== Random Forest Classification Report ===")
    print(classification_report(y_test, y_pred))

    plt.figure(figsize=(8, 5))
    importances.plot(kind="bar", color="#2a9d8f", edgecolor="black")
    plt.title("Random Forest Feature Importances (Titanic Dataset)")
    plt.ylabel("Mean Decrease in Impurity")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig("w3d3_rf_feature_importance.png", dpi=150)
    plt.close()

    return rf_acc, rf_f1, rf


def benchmark_logistic_regression(X_train, X_test, y_train, y_test):
    """Fit StandardScaler on train set only and evaluate Logistic Regression."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)

    return accuracy_score(y_test, y_pred), f1_score(y_test, y_pred), lr


def main():
    X_train, X_test, y_train, y_test = load_data("cleaned_df.csv")

    dt_acc, dt_f1, _ = train_and_visualize_tree(X_train, X_test, y_train, y_test)
    rf_acc, rf_f1, rf_model = train_random_forest(X_train, X_test, y_train, y_test)
    lr_acc, lr_f1, _ = benchmark_logistic_regression(X_train, X_test, y_train, y_test)

    summary = pd.DataFrame({
        "Model": [
            "Logistic Regression (Scaled)",
            "Tuned Decision Tree (Depth 4)",
            "Random Forest (100 Trees)",
        ],
        "Test Accuracy": [round(lr_acc, 4), round(dt_acc, 4), round(rf_acc, 4)],
        "F1-Score": [round(lr_f1, 4), round(dt_f1, 4), round(rf_f1, 4)],
    })
    print("=== Final Model Comparison (Accuracy & F1-Score) ===")
    print(summary.to_string(index=False))

    joblib.dump(rf_model, "model_v1.joblib")
    print("\nSaved Random Forest model to model_v1.joblib")


if __name__ == "__main__":
    main()
