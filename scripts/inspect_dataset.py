from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hrpredict.data import prepare_dataset, read_employee_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate and summarize the employee CSV.")
    parser.add_argument("csv", nargs="?", default=str(ROOT / "data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv"))
    args = parser.parse_args()
    df = read_employee_csv(args.csv)
    X, y, info = prepare_dataset(df)
    print("Shape:", df.shape)
    print("Candidate model matrix:", X.shape)
    print("Class counts:", y.value_counts().to_dict())
    print("Preparation details:", info)
    print("Columns:", list(df.columns))


if __name__ == "__main__":
    main()
