from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrpredict.data import prepare_dataset, read_employee_csv
from hrpredict.model import train_models, save_artifact


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HRPredict AI from an employee attrition CSV.")
    parser.add_argument("csv", nargs="?", default=str(ROOT / "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"))
    parser.add_argument("--output", default=str(ROOT / "models/hrpredict_model.joblib"))
    args = parser.parse_args()

    df = read_employee_csv(args.csv)
    X, y, info = prepare_dataset(df)
    result = train_models(X, y)
    save_artifact(result["artifact"], args.output)
    print("Data summary:", info)
    print("Selected model:", result["metrics"]["selected_model"])
    for name, metrics in result["metrics"]["models"].items():
        print(name, {k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)})
    print("Saved model to:", args.output)


if __name__ == "__main__":
    main()
