from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
ARTIFACT_SCHEMA_VERSION = 2


def _make_preprocessor(X: pd.DataFrame, *, dense: bool = False) -> ColumnTransformer:
    """Create leakage-safe preprocessing fitted only on each training fold."""
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=not dense)),
        ]
    )
    transformers = []
    if numeric_cols:
        transformers.append(("numeric", numeric_pipeline, numeric_cols))
    if categorical_cols:
        transformers.append(("categorical", categorical_pipeline, categorical_cols))
    return ColumnTransformer(transformers=transformers, remainder="drop")


def _metrics_from_probabilities(
    y_true: pd.Series | np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    y_array = np.asarray(y_true, dtype=int)
    pred = (np.asarray(probabilities) >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_array, pred)),
        "precision": float(precision_score(y_array, pred, zero_division=0)),
        "recall": float(recall_score(y_array, pred, zero_division=0)),
        "f1": float(f1_score(y_array, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_array, probabilities)),
        "average_precision": float(average_precision_score(y_array, probabilities)),
        "confusion_matrix": confusion_matrix(y_array, pred, labels=[0, 1]).tolist(),
        "threshold": float(threshold),
    }


def train_models(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    dataset_hash: str | None = None,
) -> dict[str, Any]:
    """Train and compare three CPU-friendly classifiers on a stratified holdout split.

    The selected model is based on holdout average precision, with recall used as
    a tie-breaker. No employee-level record is used for model selection after the
    holdout metrics have been calculated.
    """
    if len(X) < 40:
        raise ValueError("At least 40 usable employee records are recommended for training.")
    if y.value_counts().min() < 5:
        raise ValueError("At least five examples of each attrition class are required.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )

    models: dict[str, Pipeline] = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(X_train)),
                ("classifier", LogisticRegression(
                    max_iter=2500,
                    class_weight="balanced",
                    C=0.7,
                    random_state=RANDOM_STATE,
                )),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(X_train)),
                ("classifier", RandomForestClassifier(
                    n_estimators=220,
                    max_features="sqrt",
                    min_samples_leaf=2,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                )),
            ]
        ),
        "Hist Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", _make_preprocessor(X_train, dense=True)),
                ("classifier", HistGradientBoostingClassifier(
                    max_iter=140,
                    learning_rate=0.08,
                    max_leaf_nodes=15,
                    min_samples_leaf=18,
                    l2_regularization=1.0,
                    class_weight="balanced",
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                )),
            ]
        ),
    }

    evaluated: dict[str, dict[str, Any]] = {}
    fitted: dict[str, Pipeline] = {}
    probabilities_by_model: dict[str, list[float]] = {}
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        fitted[name] = pipeline
        evaluated[name] = _metrics_from_probabilities(y_test, probabilities, 0.5)
        probabilities_by_model[name] = probabilities.astype(float).tolist()

    best_name = max(
        evaluated,
        key=lambda name: (evaluated[name]["average_precision"], evaluated[name]["recall"]),
    )
    best_model = fitted[best_name]

    # Low-repeat permutation importance keeps training practical on a student laptop.
    perm = permutation_importance(
        best_model,
        X_test,
        y_test,
        scoring="average_precision",
        n_repeats=3,
        random_state=RANDOM_STATE,
        n_jobs=1,
        max_samples=0.85,
    )
    importance = pd.DataFrame(
        {"feature": X.columns, "importance": perm.importances_mean}
    ).sort_values("importance", ascending=False, ignore_index=True)

    metrics_summary = {
        "models": evaluated,
        "selected_model": best_name,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "threshold": 0.5,
        "positive_class": "Yes",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    artifact = {
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "dataset_hash": dataset_hash,
        "model": best_model,
        "model_name": best_name,
        "feature_columns": X.columns.tolist(),
        "threshold": 0.5,
        "metrics": metrics_summary,
        "feature_importance": importance.to_dict(orient="records"),
        "test_target": np.asarray(y_test, dtype=int).tolist(),
        "test_probabilities": probabilities_by_model,
    }
    return {
        "artifact": artifact,
        "metrics": metrics_summary,
        "feature_importance": importance,
        "X_test": X_test,
        "y_test": y_test,
        "probabilities_by_model": probabilities_by_model,
    }


def metrics_at_threshold(
    y_true: list[int] | np.ndarray,
    probabilities: list[float] | np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Recalculate class metrics for an interactive probability threshold."""
    threshold = float(np.clip(threshold, 0.01, 0.99))
    return _metrics_from_probabilities(y_true, np.asarray(probabilities), threshold)


def predict_employee(artifact: dict[str, Any], employee: pd.DataFrame) -> tuple[float, str]:
    """Return predicted attrition probability and the model-threshold class."""
    expected = artifact["feature_columns"]
    missing = [col for col in expected if col not in employee.columns]
    if missing:
        raise ValueError("Prediction data is missing columns: " + ", ".join(missing))
    aligned = employee.loc[:, expected].copy()
    probability = float(artifact["model"].predict_proba(aligned)[0, 1])
    label = "Yes" if probability >= float(artifact.get("threshold", 0.5)) else "No"
    return probability, label


def save_artifact(artifact: dict[str, Any], path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination, compress=3)
    return destination


def load_artifact(path: str | Path) -> dict[str, Any]:
    return joblib.load(path)
