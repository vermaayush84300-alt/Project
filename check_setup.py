"""Check whether the active Python environment can run HRPredict AI."""
from __future__ import annotations

import importlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REQUIRED_MODULES = {
    "streamlit": "streamlit",
    "pandas": "pandas",
    "numpy": "numpy",
    "sklearn": "scikit-learn",
    "plotly": "plotly",
    "joblib": "joblib",
}

print("=" * 64)
print("HRPredict AI - Environment Diagnostic")
print("=" * 64)
print("Project folder     :", ROOT)
print("Python executable  :", sys.executable)
print("Python version     :", sys.version.replace("\n", " "))
print("Python requirement : 3.11 or newer")
print()

problems: list[str] = []
if sys.version_info < (3, 11):
    problems.append("Python 3.11 or newer is required.")

print("Dependency check:")
for module_name, package_name in REQUIRED_MODULES.items():
    if importlib.util.find_spec(module_name) is None:
        print(f"  MISSING  {package_name}")
        problems.append(f"Missing package: {package_name}")
    else:
        try:
            module = importlib.import_module(module_name)
            version = getattr(module, "__version__", "installed")
            print(f"  OK       {package_name} ({version})")
        except Exception as exc:  # Report import-time binary/version conflicts.
            print(f"  ERROR    {package_name}: {type(exc).__name__}: {exc}")
            problems.append(f"Could not import {package_name}: {exc}")

csv_path = ROOT / "data" / "raw" / "WA_Fn-UseC_-HR-Employee-Attrition.csv"
print()
print("Dataset check:")
if not csv_path.exists():
    print("  MISSING ", csv_path)
    problems.append("Bundled CSV dataset is missing from data/raw/.")
else:
    print("  OK      ", csv_path.name)
    try:
        from hrpredict.data import prepare_dataset, read_employee_csv

        raw = read_employee_csv(csv_path)
        X, y, info = prepare_dataset(raw)
        print(f"  OK       {len(raw):,} rows, {raw.shape[1]} columns")
        print(f"  OK       {X.shape[1]} model features")
        print(f"  OK       Attrition classes: {info['class_counts']}")
    except Exception as exc:
        print(f"  ERROR    {type(exc).__name__}: {exc}")
        problems.append(f"Dataset validation failed: {type(exc).__name__}: {exc}")

print()
if problems:
    print("RESULT: SETUP NEEDS ATTENTION")
    for item in problems:
        print(" -", item)
    print()
    print("Try this from the HRPredict_AI folder:")
    print(r".\.venv\Scripts\python.exe -m pip install -r requirements.txt")
    raise SystemExit(1)

print("RESULT: DEPENDENCIES AND DATASET LOOK READY")
print("Start the app with:")
print(r".\.venv\Scripts\python.exe -m streamlit run app.py")
