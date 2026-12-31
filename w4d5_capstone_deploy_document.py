import datetime
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# 1. Load dataset & perform stratified split
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Define leakage-free pipelines with balanced class weights
pipe_lr = Pipeline([
    ('scaler', StandardScaler()),
    (
        'clf',
        LogisticRegression(
            max_iter=1000,
            solver='liblinear',
            class_weight='balanced',
            random_state=42,
        ),
    ),
])

pipe_rf = Pipeline([
    ('scaler', StandardScaler()),
    (
        'clf',
        RandomForestClassifier(
            n_estimators=200,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1,
        ),
    ),
])

models = {'Logistic Regression': pipe_lr, 'Random Forest': pipe_rf}


# 3. Reusable evaluation helper with 5-fold CV
def evaluate_pipeline(name, pipeline, X_tr, X_te, y_tr, y_te, X_all, y_all):
  cv_auc = cross_val_score(
      pipeline, X_all, y_all, cv=5, scoring='roc_auc'
  ).mean()
  pipeline.fit(X_tr, y_tr)
  y_pred = pipeline.predict(X_te)
  y_prob = pipeline.predict_proba(X_te)[:, 1]

  print(f'\n=== {name} Classification Report ===')
  print(classification_report(y_te, y_pred, target_names=data.target_names))

  return {
      'Model': name,
      'Accuracy': round(accuracy_score(y_te, y_pred), 4),
      'Precision': round(precision_score(y_te, y_pred), 4),
      'Recall': round(recall_score(y_te, y_pred), 4),
      'F1-Score': round(f1_score(y_te, y_pred), 4),
      'Test ROC-AUC': round(roc_auc_score(y_te, y_prob), 4),
      '5-Fold CV ROC-AUC': round(cv_auc, 4),
  }


results = [
    evaluate_pipeline(name, pipe, X_train, X_test, y_train, y_test, X, y)
    for name, pipe in models.items()
]

comparison_df = pd.DataFrame(results)
print('\n=== Model Comparison Summary ===')
print(comparison_df.to_string(index=False))

# Export metrics table to CSV
comparison_df.to_csv('w4d5_model_comparison.csv', index=False)
print('\nSaved comparison table to w4d5_model_comparison.csv')

# 4. Plot Confusion Matrix & ROC-AUC Curve side-by-side
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

ConfusionMatrixDisplay.from_estimator(
    pipe_lr,
    X_test,
    y_test,
    display_labels=data.target_names,
    cmap='Blues',
    ax=axes[0],
)
axes[0].set_title('Confusion Matrix — Logistic Regression')

RocCurveDisplay.from_estimator(
    pipe_lr, X_test, y_test, ax=axes[1], name='Logistic Regression'
)
RocCurveDisplay.from_estimator(
    pipe_rf, X_test, y_test, ax=axes[1], name='Random Forest'
)
axes[1].plot([0, 1], [0, 1], 'k--', label='Random Baseline (AUC = 0.50)')
axes[1].set_title('ROC-AUC Comparison')
axes[1].legend()

plt.tight_layout()
plt.savefig('w4d5_cm_roc_comparison.png', dpi=300)
plt.show()

# 5. Automatically select & save the winning pipeline with a timestamped filename
best = max(results, key=lambda r: r['Test ROC-AUC'])
best_name = best['Model']
best_pipe = models[best_name]

ts = datetime.datetime.now().strftime('%Y%m%d_%H%M')
model_filename = f"w4d5_{best_name.replace(' ', '_').lower()}_{ts}.joblib"
joblib.dump(best_pipe, model_filename)
print(
    f"\nSaved winning model ({best_name}, Test ROC-AUC={best['Test ROC-AUC']}) to"
    f' {model_filename}'
)
