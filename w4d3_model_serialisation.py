"""W4D3: Model Serialisation using joblib and pickle."""

from __future__ import annotations

import json
import logging
import pickle
import platform
import time
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import load_wine
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)
RANDOM_STATE = 42


def train_pipeline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    artifacts_dir: Path,
) -> Pipeline:
    """Train a leakage-free pipeline and save hyperparameter metadata."""
    np.random.seed(RANDOM_STATE)
    params = {"alpha": 1.0, "max_iter": 1000, "random_state": RANDOM_STATE}


    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(**params)),
    ])
    pipeline.fit(X_train, y_train)

    metadata = {
        "hyperparameters": params,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "n_train_samples": len(X_train),
    }
    metadata_path = artifacts_dir / "metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return pipeline


def _time_load(
    load_fn: Callable[[Path], Any],
    file_path: Path,
    repeats: int = 5,
) -> float:
    """Return average load time in milliseconds over repeated runs."""
    total_ms = 0.0
    for _ in range(repeats):
        t0 = time.perf_counter()
        load_fn(file_path)
        total_ms += (time.perf_counter() - t0) * 1000
    return total_ms / repeats


def _load_pickle(file_path: Path) -> Any:
    """Safely load a pickled object using a context manager."""
    with open(file_path, "rb") as file_handle:
        return pickle.load(file_handle)


def serialise_and_benchmark(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    artifacts_dir: Path,
) -> None:
    """Save model with joblib and pickle, then benchmark size and speed."""
    joblib_path = artifacts_dir / "wine_model_v1.joblib"
    pickle_path = artifacts_dir / "wine_model_v1.pkl"

    joblib.dump(model, joblib_path, compress=3)

    with open(pickle_path, "wb") as file_handle:
        pickle.dump(model, file_handle, protocol=pickle.HIGHEST_PROTOCOL)

    joblib_ms = _time_load(joblib.load, joblib_path, repeats=5)
    pickle_ms = _time_load(_load_pickle, pickle_path, repeats=5)

    loaded_joblib = joblib.load(joblib_path)
    loaded_pickle = _load_pickle(pickle_path)

    # Verify identical class predictions and probability outputs
    sample_inputs = X_test.iloc[:2]
    pred_joblib = loaded_joblib.predict(sample_inputs)
    pred_pickle = loaded_pickle.predict(sample_inputs)
    prob_joblib = loaded_joblib.predict_proba(sample_inputs)
    prob_pickle = loaded_pickle.predict_proba(sample_inputs)

    if not (
        np.array_equal(pred_joblib, pred_pickle)
        and np.allclose(prob_joblib, prob_pickle)
    ):
        LOGGER.error("Serialisation mismatch between joblib and pickle!")
        raise ValueError("Loaded models produced different outputs.")

    # Full test evaluation
    y_pred = loaded_joblib.predict(X_test)
    y_prob = loaded_joblib.predict_proba(X_test)
    assert y_prob.shape[1] == len(np.unique(y_test)), "Class count mismatch"

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(
        y_test, y_prob, multi_class="ovr", average="weighted"
    )

    joblib_kb = joblib_path.stat().st_size / 1024
    pickle_kb = pickle_path.stat().st_size / 1024

    LOGGER.info(
        "Joblib -> Size: %.2f KB | Avg Load (5 runs): %.3f ms",
        joblib_kb,
        joblib_ms,
    )
    LOGGER.info(
        "Pickle -> Size: %.2f KB | Avg Load (5 runs): %.3f ms",
        pickle_kb,
        pickle_ms,
    )
    LOGGER.info("Sample Predictions (2 inputs): %s", pred_joblib.tolist())
    LOGGER.info("Verified Test Accuracy: %.4f | ROC-AUC: %.4f", acc, auc)


def main() -> None:
    """Execute model training, serialisation, and verification."""
    artifacts_dir = Path("artifacts")
    artifacts_dir.mkdir(exist_ok=True)

    data = load_wine(as_frame=True)
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data.target,
    )
    model = train_pipeline(X_train, y_train, artifacts_dir)
    serialise_and_benchmark(model, X_test, y_test, artifacts_dir)


if __name__ == "__main__":
    main()
