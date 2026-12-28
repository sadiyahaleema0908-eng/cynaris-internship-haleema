from datetime import datetime
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc
from sklearn.metrics import classification_report
from sklearn.metrics import f1_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.model_selection import GridSearchCV
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_validate
from sklearn.model_selection import learning_curve
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def get_continuous_scores(estimator: BaseEstimator, X: pd.DataFrame) -> np.ndarray:
    """Return positive-class probabilities or decision scores for ROC/AUC."""
    if hasattr(estimator, "predict_proba"):
        return estimator.predict_proba(X)[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    raise ValueError(
        f"{type(estimator).__name__} supports neither predict_proba nor decision_function."
    )


def run_pipeline(save_outputs: bool = True) -> dict:
    """Train classifiers on the Breast-Cancer dataset, tune Random Forest, and evaluate.

    Steps:
    1. Load Breast-Cancer data and create a stratified train/test split.
    2. Tune Random Forest with GridSearchCV and log CV results to CSV.
    3. Cross-validate and fit Logistic Regression, Decision Tree, and tuned Random Forest.
    4. Compute precision, recall, F1, and ROC-AUC; save ROC and learning-curve plots.
    5. Persist the best model with joblib.
    """
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name="target")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Hyper-parameter tuning for Random Forest (n_jobs=1 avoids Windows spawn overhead)
    rf_grid = {
        "randomforestclassifier__n_estimators": list((100, 200)),
        "randomforestclassifier__max_depth": list((None, 5, 10)),
        "randomforestclassifier__min_samples_split": list((2, 5)),
    }
    rf_search = GridSearchCV(
        estimator=make_pipeline(RandomForestClassifier(random_state=42)),
        param_grid=rf_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=1,
        verbose=1,
    )
    rf_search.fit(X_train, y_train)
    print(f"Best RF Params: {rf_search.best_params_}")

    output_dir = Path("outputs")
    models_dir = Path("models")
    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
        models_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rf_search.cv_results_).to_csv(
            output_dir / "rf_gridsearch_results.csv", index=False
        )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, random_state=42)
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(max_depth=5, random_state=42)
        ),
        "Random Forest (Tuned)": rf_search.best_estimator_,
    }

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    rows = []
    fitted = {}

    for name, model in models.items():
        cv_scores = cross_validate(
            model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )
        model.fit(X_train, y_train)

        y_score = get_continuous_scores(model, X_test)
        y_pred = model.predict(X_test)
        fitted[name] = {"model": model, "y_score": y_score}

        rows.append(
            {
                "model": name,
                "cv_roc_auc": cv_scores["test_roc_auc"].mean(),
                "test_precision": precision_score(y_test, y_pred),
                "test_recall": recall_score(y_test, y_pred),
                "test_f1": f1_score(y_test, y_pred),
                "test_roc_auc": roc_auc_score(y_test, y_score),
            }
        )
        print(f"\n=== {name} ===")
        print(classification_report(y_test, y_pred, digits=3))

    summary_df = pd.DataFrame(rows).sort_values(by="test_roc_auc", ascending=False)
    print("\n=== Model Comparison ===")
    print(summary_df.to_string(index=False))

    best_name = summary_df.iloc[0]["model"]
    best_slug = best_name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")

    if save_outputs:
        # 1. ROC Curves using cached y_score
        plt.figure(figsize=(7, 5))
        for name, artifacts in fitted.items():
            fpr, tpr, _ = roc_curve(y_test, artifacts["y_score"])
            roc_auc = auc(fpr, tpr)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")

        plt.plot([0, 1], [0, 1], "k--", label="Random Chance")
        plt.xlabel("False Positive Rate (FPR)")
        plt.ylabel("True Positive Rate (TPR)")
        plt.title("W4D1 ROC Curves — Model Comparison")
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(output_dir / f"w4d1_roc_curves_{timestamp}.png", dpi=150)
        plt.close()

        # 2. Learning Curve for best model
        train_sizes, train_scores, val_scores = learning_curve(
            models[best_name],
            X_train,
            y_train,
            cv=cv,
            scoring="roc_auc",
            train_sizes=np.linspace(0.2, 1.0, 5),
            n_jobs=1,
        )

        plt.figure(figsize=(7, 5))
        plt.plot(train_sizes, train_scores.mean(axis=1), "o-", label="Train ROC-AUC")
        plt.plot(train_sizes, val_scores.mean(axis=1), "o-", label="CV ROC-AUC")
        plt.xlabel("Training Set Size")
        plt.ylabel("ROC-AUC")
        plt.title(f"Learning Curve — {best_name}")
        plt.legend()
        plt.tight_layout()
        plt.savefig(
            output_dir / f"{best_slug}_learning_curve_{timestamp}.png", dpi=150
        )
        plt.close()

        # 3. Persist best model
        model_path = models_dir / f"{best_slug}_model.joblib"
        joblib.dump(fitted[best_name]["model"], model_path)
        print(f"\nSaved best model ({best_name}) -> {model_path}")

    return {"summary": summary_df, "fitted": fitted, "best_name": best_name}


def main() -> None:
    """Entry point to execute the W4D1 evaluation and tuning pipeline."""
    run_pipeline(save_outputs=True)


if __name__ == "__main__":
    main()
