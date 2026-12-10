"""Train, evaluate, and benchmark the StreamShield multi-label classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from streamshield.classifier import train_and_evaluate  # noqa: E402
from streamshield.dataset import (  # noqa: E402
    DEFAULT_DATASET_PATH,
    build_dataset,
    load_kaggle_training_csv,
    save_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and benchmark the StreamShield classifier.")
    parser.add_argument(
        "--kaggle-csv",
        type=Path,
        help="Optional Jigsaw competition train.csv to augment toxicity training.",
    )
    args = parser.parse_args()

    kaggle_samples = load_kaggle_training_csv(args.kaggle_csv) if args.kaggle_csv else None
    samples = build_dataset(seed=42)
    save_dataset(samples, DEFAULT_DATASET_PATH)
    clf = train_and_evaluate(
        dataset_path=DEFAULT_DATASET_PATH,
        additional_train_samples=kaggle_samples,
    )
    print(json.dumps(clf.evaluation_report, indent=2))


if __name__ == "__main__":
    main()
