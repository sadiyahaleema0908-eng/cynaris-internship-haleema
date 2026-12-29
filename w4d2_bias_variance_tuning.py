import time
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

# 1. Load dataset & create a stratified 80/20 split
# (Swap in your cleaned Titanic X, y if writing EVALUATION_REPORT.md for Project 1)
X, y = load_wine(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 2. Baseline Decision Tree (prone to high variance if unpruned)
dt_base = DecisionTreeClassifier(random_state=42)
dt_base.fit(X_train, y_train)

# 3. GridSearchCV on L2-Regularised Logistic Regression
# Smaller C = stronger regularisation (higher bias, lower variance)
lr_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000, random_state=42)),
])
lr_param_grid = {
    "clf__C": [0.01, 0.1, 1.0, 10.0, 100.0],
}
t0 = time.perf_counter()
lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    cv=5,
    scoring="f1_weighted",
    n_jobs=-1,
)
lr_grid.fit(X_train, y_train)
lr_time = time.perf_counter() - t0

# 4. RandomizedSearchCV on Random Forest
# Controls variance via tree depth, leaf size, and feature subsampling
rf_param_dist = {
    "n_estimators": list((100, 200, 300, 500)),
    "max_depth": list((None, 3, 5, 8, 12)),
    "min_samples_split": list((2, 5, 10)),
    "min_samples_leaf": list((1, 2, 4)),
    "max_features": list(("sqrt", "log2")),
}


t0 = time.perf_counter()
rf_random = RandomizedSearchCV(
    estimator=RandomForestClassifier(random_state=42),
    param_distributions=rf_param_dist,
    n_iter=15,
    cv=5,
    scoring="f1_weighted",
    random_state=42,
    n_jobs=-1,
)
rf_random.fit(X_train, y_train)
rf_time = time.perf_counter() - t0

print(f"GridSearchCV (LogReg) Best Params : {lr_grid.best_params_} | Time: {lr_time:.2f}s")
print(f"RandomizedSearchCV (RF) Best Params: {rf_random.best_params_} | Time: {rf_time:.2f}s\n")

# 5. Evaluate all models on the held-out test set
models = [
    ("Decision Tree (Baseline)", dt_base),
    ("Logistic Regression (GridSearch)", lr_grid.best_estimator_),
    ("Random Forest (RandomizedSearch)", rf_random.best_estimator_),
]

rows = []
for name, model in models:
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    auc = (
        roc_auc_score(y_test, y_prob[:, 1])
        if y_prob.shape[1] == 2
        else roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
    )
    rows.append({
        "Model": name,
        "Train Acc": round(accuracy_score(y_train, model.predict(X_train)), 4),
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, average="weighted"), 4),
        "Recall": round(recall_score(y_test, y_pred, average="weighted"), 4),
        "F1": round(f1_score(y_test, y_pred, average="weighted"), 4),
        "AUC": round(auc, 4),
    })

results_df = pd.DataFrame(rows)
print(results_df.to_string(index=False))
