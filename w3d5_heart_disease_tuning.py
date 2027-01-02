import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def prepare_titanic_data(filepath: str):
    """Load Titanic CSV, handle missing values, and encode categorical features."""
    df = pd.read_csv(filepath)

    # Fill any remaining missing values in age and embarked
    df["age"] = df["age"].fillna(df["age"].median())
    df["fare"] = df["fare"].fillna(df["fare"].median())
    df["embarked"] = df["embarked"].fillna(df["embarked"].mode()[0])

    # Create encoded columns matching starter code format
    df["sex_enc"] = df["sex"].map({"female": 0, "male": 1})
    embarked_dummies = pd.get_dummies(
        df["embarked"], prefix="embarked", drop_first=True, dtype=int
    )
    df = pd.concat([df, embarked_dummies], axis=1)

    features = ["pclass", "sex_enc", "age", "fare", "embarked_Q", "embarked_S"]
    X = df[features]
    y = df["survived"]
    return X, y


def train_and_tune(X_train: pd.DataFrame, y_train: pd.Series):
    """Tune SVM (GridSearchCV) and KNN (RandomizedSearchCV) using StratifiedKFold."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 1. Pipeline + GridSearchCV for Support Vector Machine
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(probability=True, random_state=42))
    ])
    svm_param_grid = {
        "svm__C": [0.1, 1, 10],
        "svm__kernel": ["rbf", "linear"],
        "svm__gamma": ["scale", "auto"]
    }
    grid_search = GridSearchCV(
        svm_pipe, param_grid=svm_param_grid, cv=cv, scoring="accuracy", n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    # 2. Pipeline + RandomizedSearchCV for K-Nearest Neighbors
    knn_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier())
    ])
    knn_param_dist = {
        "knn__n_neighbors": list(range(3, 21, 2)),
        "knn__weights": ["uniform", "distance"],
        "knn__metric": ["euclidean", "manhattan"]
    }
    random_search = RandomizedSearchCV(
        knn_pipe, param_distributions=knn_param_dist, n_iter=10,
        cv=cv, scoring="accuracy", random_state=42, n_jobs=-1
    )
    random_search.fit(X_train, y_train)

    print(f"Best SVM CV Accuracy: {grid_search.best_score_:.4f} | Params: {grid_search.best_params_}")
    print(f"Best KNN CV Accuracy: {random_search.best_score_:.4f} | Params: {random_search.best_params_}")

    best_model = (
        grid_search.best_estimator_
        if grid_search.best_score_ >= random_search.best_score_
        else random_search.best_estimator_
    )
    return best_model


def predict_passenger(model_path: str, passenger_features: list) -> str:
    """Load serialized model and return human-readable survival prediction."""
    loaded_model = joblib.load(model_path)
    columns = ["pclass", "sex_enc", "age", "fare", "embarked_Q", "embarked_S"]
    sample_df = pd.DataFrame([passenger_features], columns=columns)
    pred = loaded_model.predict(sample_df)[0]
    prob = loaded_model.predict_proba(sample_df)[0][1]
    status = "Survived" if pred == 1 else "Did not survive"
    return f"{status} (Survival Probability: {prob:.2%})"


if __name__ == "__main__":
    X, y = prepare_titanic_data("cleaned_df.csv")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    best_estimator = train_and_tune(X_train, y_train)
    print(f"Test Set Accuracy: {best_estimator.score(X_test, y_test):.4f}")

    MODEL_FILE = "titanic_model.pkl"
    joblib.dump(best_estimator, MODEL_FILE)
    print(f"Model saved successfully to {MODEL_FILE}")

    # Test with 2 distinct sample passenger inputs
    # Format: [pclass, sex_enc, age, fare, embarked_Q, embarked_S]
    sample_1 = [3, 1, 22.0, 7.25, 0, 1]   # 3rd class male, age 22, embarked S
    sample_2 = [1, 0, 29.0, 120.0, 0, 0]  # 1st class female, age 29, embarked C

    print("Sample 1 Prediction:", predict_passenger(MODEL_FILE, sample_1))
    print("Sample 2 Prediction:", predict_passenger(MODEL_FILE, sample_2))



