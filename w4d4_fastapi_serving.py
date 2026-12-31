"""
W4D4: Imbalanced Data Handling & FastAPI Model Serving Endpoint
"""

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------
# 1. Create Imbalanced Dataset & Train Balanced Model
# ---------------------------------------------------------
X, y = make_classification(
    n_samples=1000,
    n_features=4,
    weights=[0.90, 0.10],  # 90% Class 0, 10% Class 1 (imbalanced)
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# Use class_weight='balanced' inside a leakage-free Pipeline
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(class_weight="balanced", random_state=42)),
])
pipeline.fit(X_train, y_train)

# Threshold Optimisation (lowering threshold from 0.50 to 0.35 to boost recall)
y_probs = pipeline.predict_proba(X_test)[:, 1]
custom_threshold = 0.35
y_pred_tuned = (y_probs >= custom_threshold).astype(int)

print(f"ROC-AUC Score: {roc_auc_score(y_test, y_probs):.4f}")
print("\nClassification Report (Threshold = 0.35):")
print(classification_report(y_test, y_pred_tuned))

# Save trained pipeline
joblib.dump(pipeline, "balanced_model.pkl")

# ---------------------------------------------------------
# 2. FastAPI Model Serving Endpoint
# ---------------------------------------------------------
app = FastAPI(title="W4D4 ML Model Serving API", version="1.0")
model = joblib.load("balanced_model.pkl")


class PredictionInput(BaseModel):
    feature_1: float
    feature_2: float
    feature_3: float
    feature_4: float


@app.get("/")
def health_check():
    return {"status": "healthy", "model": "Balanced Logistic Regression"}


@app.post("/predict")
def predict(data: PredictionInput):
    features = np.array([[
        data.feature_1,
        data.feature_2,
        data.feature_3,
        data.feature_4,
    ]])
    prob = float(model.predict_proba(features)[0][1])
    prediction = int(prob >= custom_threshold)
    return {
        "prediction": prediction,
        "probability": round(prob, 4),
        "threshold_used": custom_threshold,
    }
