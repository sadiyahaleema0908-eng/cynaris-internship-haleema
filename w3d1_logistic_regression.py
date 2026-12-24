"""W3D1 Project Task: Logistic Regression Train & Evaluate on Titanic Matrices."""

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def main() -> None:
    X_train = pd.read_csv("X_train_final.csv")
    X_test = pd.read_csv("X_test_final.csv")
    y_train = pd.read_csv("y_train_final.csv").squeeze()
    y_test = pd.read_csv("y_test_final.csv").squeeze()

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))

if __name__ == "__main__":
    main()
