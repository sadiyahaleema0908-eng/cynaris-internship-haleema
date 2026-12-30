"""
AI/ML — Project 1 — Beginner: Titanic Classification Pipeline
Week 1 Milestone: Dataset Prep, Preprocessing & Baseline Model
"""

import pandas as pd
import numpy as np
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Load Dataset (891 rows, 15 columns)
df = sns.load_dataset("titanic")
raw_shape = df.shape
null_counts = df.isnull().sum()[df.isnull().sum() > 0].to_dict()

# Select core features and target
features = ["pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
target = "survived"

X = df[features].copy()
y = df[target].copy()

# 2. Preprocessing Pipeline (Null handling, Categorical Encoding, Normalization)
numeric_features = ["pclass", "age", "sibsp", "parch", "fare"]
categorical_features = ["sex", "embarked"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# 3. Stratified Train/Test Split (80% Train / 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# 4. Train Baseline Logistic Regression Model
baseline_clf = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000, random_state=42))
])

baseline_clf.fit(X_train, y_train)

# 5. Evaluate Baseline Accuracy
y_pred = baseline_clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)
report = classification_report(y_test, y_pred, target_names=["Did Not Survive (0)", "Survived (1)"])

print(f"Baseline Logistic Regression Test Accuracy: {acc:.2%}")
print("\nClassification Report:\n", report)

# 6. Export Cleaned Dataset & 1-Page Summary
df.to_csv("titanic_cleaned_w1.csv", index=False)

summary = f"""WEEK 1 MILESTONE SUMMARY — TITANIC CLASSIFICATION PIPELINE
Dataset Preparation, Preprocessing & Baseline Model

1. DATASET STATISTICS
- Source: Titanic Dataset (891 passenger records x 15 raw columns)
- Selected Features (7): pclass, sex, age, sibsp, parch, fare, embarked
- Target Variable: survived (0 = Did Not Survive [549 | 61.6%], 1 = Survived [342 | 38.4%])
- Missing Values Identified: deck (688), age (177), embarked (2), embark_town (2)

2. DATA CLEANING & PREPROCESSING
- Null Handling: Imputed missing numerical 'age' values using the median; imputed missing 'embarked' values using the most frequent category; excluded sparse 'deck' column (77.2% missing).
- Categorical Encoding: Applied One-Hot Encoding (drop='first') to 'sex' and 'embarked'.
- Normalization: Applied StandardScaler (zero mean, unit variance) to numeric features (pclass, age, sibsp, parch, fare).

3. BASELINE MODEL & OUTCOMES
- Model: Logistic Regression (max_iter=1000, random_state=42)
- Train / Test Split: 712 training samples / 179 held-out test samples (80/20 stratified split)
- Held-Out Test Accuracy: {acc:.2%}

Classification Report:
{report}
GitHub Repository: https://github.com/sadiyahaleema0908-eng/cynaris-internship-haleema

"""

with open("Week1_Milestone_Summary.txt", "w", encoding="utf-8") as f:
    f.write(summary)

print("Saved 'titanic_cleaned_w1.csv' and 'Week1_Milestone_Summary.txt'")
