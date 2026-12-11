"""Lightweight smoke tests using clearly synthetic records (not project data)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from hrpredict.data import prepare_dataset
from hrpredict.model import metrics_at_threshold, predict_employee, train_models


def make_synthetic_data(n: int = 180) -> pd.DataFrame:
    rows = []
    for i in range(n):
        overtime = "Yes" if i % 3 == 0 else "No"
        age = 22 + (i * 7) % 35
        attrition = "Yes" if (overtime == "Yes" and i % 2 == 0) or (i % 11 == 0) else "No"
        rows.append({
            "EmployeeNumber": i + 1,
            "Age": age,
            "Department": ["Sales", "Research & Development", "Human Resources"][i % 3],
            "OverTime": overtime,
            "YearsAtCompany": i % 14,
            "Attrition": attrition,
            "ConstantColumn": "same",
        })
    return pd.DataFrame(rows)


def test_prepare_and_train_smoke():
    raw = make_synthetic_data()
    X, y, info = prepare_dataset(raw)
    assert "EmployeeNumber" not in X.columns
    assert "ConstantColumn" not in X.columns
    result = train_models(X, y, dataset_hash="test-hash")
    assert result["metrics"]["selected_model"] in {
        "Logistic Regression", "Random Forest", "Hist Gradient Boosting"
    }
    probability, label = predict_employee(result["artifact"], X.iloc[[0]])
    assert 0.0 <= probability <= 1.0
    assert label in {"Yes", "No"}
    assert result["artifact"]["dataset_hash"] == "test-hash"
    assert len(result["probabilities_by_model"]) == 3


def test_threshold_metrics_update_with_threshold():
    y_true = [0, 0, 1, 1]
    probabilities = [0.1, 0.4, 0.6, 0.9]
    low = metrics_at_threshold(y_true, probabilities, 0.3)
    high = metrics_at_threshold(y_true, probabilities, 0.8)
    assert low["threshold"] == 0.3
    assert high["threshold"] == 0.8
    assert low["recall"] >= high["recall"]
