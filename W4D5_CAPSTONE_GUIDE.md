# W4D5 1M Capstone Guide — Classification, Serialization & Serving

**Author:** Haleema Sadiya  
**Repository:** `cynaris-internship-haleema` (`numpy-fundamentals`)  
**Stack:** Python · NumPy · Pandas · Scikit-Learn · Joblib · FastAPI · Matplotlib

---

## 1. Deliverables Overview

- `w4d5_final_capstone.py` — Trains and compares `LogisticRegression` vs. `RandomForestClassifier` using 5-fold cross-validation, plots evaluation curves, and saves the winning pipeline.
- `w4d5_final_metrics_plot.png` — Side-by-side Confusion Matrix and ROC-AUC curve comparison.
- `w4d5_final_model_pipeline.joblib` — Serialized Scikit-Learn `Pipeline` (`StandardScaler` + winning classifier) ready for REST API inference.
- `W4D5_FINAL_EVALUATION.md` & `w4d5_final_comparison.csv` — Complete evaluation report and exported metrics table.
- `w4d5_requirements.txt` — Locked Python environment dependencies.

---

## 2. How to Run Locally

```bash
# 1. Activate virtual environment
.\venv\Scripts\activate

# 2. Install exact dependencies
pip install -r w4d5_requirements.txt

# 3. Run capstone training, evaluation & model export
python w4d5_final_capstone.py
```

---

## 3. FastAPI Inference Usage

Load `w4d5_final_model_pipeline.joblib` inside your FastAPI service (`w4d4_fastapi_serving.py`) so incoming JSON feature arrays are automatically scaled and scored with zero training-serving skew:

```python
import joblib
import numpy as np

model = joblib.load('w4d5_final_model_pipeline.joblib')
prediction = model.predict(np.array([features]))
```
