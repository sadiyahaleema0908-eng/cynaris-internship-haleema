import joblib
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Prepare synthetic data
X, y = make_classification(
    n_samples=500,
    n_features=10,
    n_informative=6,
    random_state=42,
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42,
)

# 2. Baseline 5-fold CV with Random Forest
rf = RandomForestClassifier(random_state=42)

cv_scores = cross_val_score(rf, X_train, y_train, cv=5, scoring="accuracy")
print(f"\nBaseline RF CV scores : {cv_scores.round(3)}")
print(f"Mean ± std           : {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")

# 3. Hyperparameter tuning with GridSearchCV
param_grid = {
    "n_estimators": list(range(50, 201, 50)),
    "max_depth": [3, 5, 10, None],
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=1,
    verbose=0,
)
grid.fit(X_train, y_train)

print("\nBest hyper-parameters :", grid.best_params_)
print(f"Best CV accuracy    : {grid.best_score_:.3f}")

best_rf = grid.best_estimator_

# 4. Final evaluation on the held-out test set
test_acc = accuracy_score(y_test, best_rf.predict(X_test))
print(f"\nTest Accuracy (best RF) : {test_acc:.3f}")

# 5. Compare with Scaled SVM & KNN
svm_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("svm", SVC(random_state=42)),
])

knn_pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5)),
])

for name, model in [("SVM", svm_pipe), ("KNN", knn_pipe)]:
    scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")
    print(f"{name} mean CV accuracy : {scores.mean():.3f}")

# 6. Save the best Random Forest model
joblib.dump(best_rf, "w3d4_best_rf_model.joblib")
print("\nSaved model -> w3d4_best_rf_model.joblib")

