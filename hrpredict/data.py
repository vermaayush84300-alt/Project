from __future__ import annotations

from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd

EXPECTED_TARGET = "Attrition"
IGNORED_ID_COLUMNS = {
    "employeenumber", "employeeid", "staffid", "recordid", "id"
}


def read_employee_csv(source: bytes | str | Path) -> pd.DataFrame:
    """Read the employee CSV from bytes or a local path, trying common encodings."""
    if isinstance(source, bytes):
        payload = source
    else:
        payload = Path(source).read_bytes()

    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "cp1252", "latin1"):
        try:
            return pd.read_csv(BytesIO(payload), encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Could not decode the CSV file: {last_error}")


def find_target_column(df: pd.DataFrame, requested: str = EXPECTED_TARGET) -> str:
    """Resolve the target column without depending on capitalization."""
    lookup = {str(col).strip().casefold(): str(col) for col in df.columns}
    actual = lookup.get(requested.casefold())
    if actual is None:
        raise ValueError(
            f"Target column '{requested}' was not found. Available columns: "
            + ", ".join(map(str, df.columns))
        )
    return actual


def normalize_target(values: pd.Series) -> pd.Series:
    """Normalize common binary attrition labels to Yes/No."""
    mapping = {
        "yes": "Yes", "y": "Yes", "true": "Yes", "1": "Yes",
        "no": "No", "n": "No", "false": "No", "0": "No",
    }
    normalized = values.astype("string").str.strip().str.casefold().map(mapping)
    return normalized


def prepare_dataset(
    raw_df: pd.DataFrame, target_column: str = EXPECTED_TARGET
) -> tuple[pd.DataFrame, pd.Series, dict[str, Any]]:
    """Clean data and split predictors from the binary target.

    Known employee identifiers and constant columns are excluded from model
    training. All other available fields are retained as candidate predictors.
    """
    if raw_df.empty:
        raise ValueError("The uploaded CSV has no rows.")

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValueError("The CSV contains duplicate column names after trimming spaces.")

    target = find_target_column(df, target_column)
    original_rows = len(df)
    duplicate_rows = int(df.duplicated().sum())
    df = df.drop_duplicates().copy()

    df[target] = normalize_target(df[target])
    missing_target_rows = int(df[target].isna().sum())
    df = df.dropna(subset=[target]).copy()

    if df.empty:
        raise ValueError("No usable rows remain after removing missing/invalid target labels.")

    classes = sorted(df[target].unique().tolist())
    if len(classes) != 2 or set(classes) != {"No", "Yes"}:
        raise ValueError(
            "Attrition must contain two classes that can be interpreted as Yes and No. "
            f"Recognized values after cleaning: {classes}"
        )

    y = df[target].map({"No": 0, "Yes": 1}).astype("int8")
    X = df.drop(columns=[target]).copy()

    # Drop known identifiers: they identify a record, rather than describe risk.
    id_cols = [c for c in X.columns if c.casefold().replace("_", "") in IGNORED_ID_COLUMNS]
    X = X.drop(columns=id_cols, errors="ignore")

    # Remove constant columns. They cannot help distinguish the two classes.
    constant_cols = [c for c in X.columns if X[c].nunique(dropna=False) <= 1]
    X = X.drop(columns=constant_cols, errors="ignore")

    # Convert boolean predictors to strings so the preprocessing pipeline treats them categorically.
    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype("string")

    if X.shape[1] == 0:
        raise ValueError("No usable predictor columns remain after cleaning.")
    if y.value_counts().min() < 2:
        raise ValueError("At least two records are required in each Attrition class to split the data.")

    info = {
        "target_column": target,
        "original_rows": original_rows,
        "rows_after_deduplication": len(raw_df.drop_duplicates()),
        "rows_used": len(df),
        "duplicate_rows_removed": duplicate_rows,
        "rows_with_missing_or_invalid_target_removed": missing_target_rows,
        "identifier_columns_dropped": id_cols,
        "constant_columns_dropped": constant_cols,
        "class_counts": {"No": int((y == 0).sum()), "Yes": int((y == 1).sum())},
        "feature_count": int(X.shape[1]),
    }
    return X, y, info
