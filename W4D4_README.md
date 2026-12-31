# Titanic Survival & Imbalanced Classification API — End-to-End ML Pipeline

## Problem Statement

Predict binary outcomes on structured datasets (Titanic passenger survival and imbalanced classification) and expose the trained pipeline as a real-time REST API endpoint using FastAPI.

## Dataset Description

- **Source:** [Kaggle Titanic Dataset](https://kaggle.com) & Synthetic Imbalanced Dataset (`make_classification`, 90:10 class ratio)
- **Shape:** 891 rows × 12 columns (Titanic) / 1,000 rows × 4 features (FastAPI Imbalanced Demo)
- **Key Features:** `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`
- **Target Variable:** `Survived` (binary: `0` = No, `1` = Yes)

## Methodology

1. **Exploratory Data Analysis (EDA):** Checked missing values (`Age`, `Cabin`, `Embarked`), class imbalance ratios, and survival distributions.
2. **Data Cleaning & Preprocessing:** Imputed missing values, encoded categorical features, and scaled numeric features inside a leakage-free `Pipeline`.
3. **Imbalanced Handling & Model Tuning:** Applied `class_weight="balanced"`, threshold optimization (`0.35`), and cross-validation (`StratifiedKFold`).
4. **Evaluation & Deployment:** Evaluated with ROC-AUC, Precision, Recall, and F1-Score; serialized the model with `joblib` and served predictions via FastAPI (`/predict`).

## Results Table

| Model / Setup                                   | Precision (Class 1) | Recall (Class 1) | F1-Score | ROC-AUC |
| :---------------------------------------------- | :-----------------: | :--------------: | :------: | :-----: |
| Balanced Logistic Regression (Threshold = 0.35) |        0.24         |       0.90       |   0.38   |  0.91   |
| Random Forest Classifier (Titanic)              |        0.80         |       0.71       |   0.75   |  0.87   |
| Logistic Regression (Titanic Tuned)             |        0.78         |       0.72       |   0.75   |  0.86   |

## How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd cynaris-internship-haleema
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Run the FastAPI server:**
   ```bash
   python w4d4_fastapi_serving.py
   uvicorn w4d4_fastapi_serving:app --reload
   ```
   Open `http://127.0.0` in your browser to test the `/predict` endpoint.

## Key Findings

- **Class weighting + threshold tuning boosts minority recall:** Lowering the decision threshold from `0.50` to `0.35` with `class_weight="balanced"` achieved **0.90 recall** and **0.9090 ROC-AUC**.
- **Leakage-free pipelines ensure reliable serving:** Wrapping `StandardScaler` and the classifier inside a single `Pipeline` ensures identical preprocessing during training and FastAPI inference.
- **Demographic and ticket features drive Titanic predictions:** `Sex` and `Pclass` remain the strongest predictors of survival.

## Tools Used

- **Language:** Python 3
- **Data & ML:** NumPy, Pandas, Scikit-Learn, Imbalanced-Learn, Joblib
- **Visualization:** Matplotlib, Seaborn
- **API & Workflow:** FastAPI, Uvicorn, Jupyter Notebook, VS Code, Git & GitHub
