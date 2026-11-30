"""CLI script to generate the CrowdPulse dataset and train the Random Forest model."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.rf_model import generate_training_dataset, train_random_forest


def main() -> None:
    df = generate_training_dataset()
    print(f"Generated dataset with {len(df)} rows.")
    metrics = train_random_forest()
    print(f"Trained Random Forest | Test Accuracy: {metrics['accuracy'] * 100:.2f}%")
    print("Feature Importances:", metrics["feature_importances"])


if __name__ == "__main__":
    main()
