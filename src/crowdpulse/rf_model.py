"""Random Forest dataset generation, training, evaluation, and live inference."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from crowdpulse.analytics import ZoneMetrics
from crowdpulse.config import DATASET_PATH, RF_METRICS_PATH, RF_MODEL_PATH, RiskLevel

FEATURE_COLUMNS: list[str] = [
    "density",
    "growth_rate",
    "speed",
    "flow_score",
    "acceleration",
    "bottleneck",
]

RISK_LABELS: list[str] = [
    RiskLevel.LOW.value,
    RiskLevel.MODERATE.value,
    RiskLevel.HIGH.value,
    RiskLevel.CRITICAL.value,
]


@dataclass(frozen=True)
class RFPrediction:
    """Random Forest prediction with per-class probabilities."""

    category: RiskLevel
    probabilities: dict[str, float]


def generate_training_dataset(
    n_samples: int = 2400,
    output_path: Path = DATASET_PATH,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a non-linearly labeled crowd-risk dataset independent of CROWD-RISE."""
    rng = np.random.default_rng(seed)

    # Sample across 4 realistic crowd regimes + boundary perturbations
    per_class = n_samples // 4
    rows: list[dict[str, float | str]] = []

    # 1. LOW: low density, steady or negative growth, normal walking speed, low turbulence
    for _ in range(per_class):
        density = rng.uniform(0.05, 0.75)
        growth = rng.uniform(-0.8, 0.6)
        speed = rng.uniform(0.5, 1.4)
        flow = rng.uniform(0.0, 0.25)
        accel = rng.uniform(-0.4, 0.4)
        bottleneck = rng.uniform(0.0, 0.20)
        rows.append(
            {
                "density": density,
                "growth_rate": growth,
                "speed": speed,
                "flow_score": flow,
                "acceleration": accel,
                "bottleneck": bottleneck,
                "risk": RiskLevel.LOW.value,
            }
        )

    # 2. MODERATE: medium density or moderate buildup, manageable flow
    for _ in range(per_class):
        density = rng.uniform(0.65, 1.45)
        growth = rng.uniform(0.2, 1.5)
        speed = rng.uniform(0.4, 1.6)
        flow = rng.uniform(0.18, 0.48)
        accel = rng.uniform(-0.8, 0.9)
        bottleneck = rng.uniform(0.15, 0.45)
        rows.append(
            {
                "density": density,
                "growth_rate": growth,
                "speed": speed,
                "flow_score": flow,
                "acceleration": accel,
                "bottleneck": bottleneck,
                "risk": RiskLevel.MODERATE.value,
            }
        )

    # 3. HIGH: dense crowd with surge OR high-speed turbulent panic at moderate density
    for _ in range(per_class):
        if rng.random() < 0.5:
            density = rng.uniform(1.30, 2.15)
            growth = rng.uniform(0.8, 2.3)
            speed = rng.uniform(0.25, 1.1)
            flow = rng.uniform(0.40, 0.72)
            accel = rng.uniform(-1.3, 1.4)
            bottleneck = rng.uniform(0.42, 0.72)
        else:
            # Panic/rush scenario at slightly lower density
            density = rng.uniform(0.95, 1.60)
            growth = rng.uniform(1.2, 2.6)
            speed = rng.uniform(1.8, 2.8)
            flow = rng.uniform(0.55, 0.85)
            accel = rng.uniform(0.8, 2.0)
            bottleneck = rng.uniform(0.30, 0.60)
        rows.append(
            {
                "density": density,
                "growth_rate": growth,
                "speed": speed,
                "flow_score": flow,
                "acceleration": accel,
                "bottleneck": bottleneck,
                "risk": RiskLevel.HIGH.value,
            }
        )

    # 4. CRITICAL: severe crush/bottleneck stall OR rapid surge + chaotic flow
    for _ in range(n_samples - 3 * per_class):
        if rng.random() < 0.6:
            # Crush/bottleneck: very high density + near-zero speed (even if growth slows)
            density = rng.uniform(1.95, 3.20)
            growth = rng.uniform(0.1, 2.8)
            speed = rng.uniform(0.02, 0.45)
            flow = rng.uniform(0.55, 0.98)
            accel = rng.uniform(-2.0, 0.5)
            bottleneck = rng.uniform(0.68, 1.00)
        else:
            # Stampede rush: high density + rapid surge + chaotic acceleration
            density = rng.uniform(1.75, 2.90)
            growth = rng.uniform(1.8, 3.5)
            speed = rng.uniform(1.5, 3.2)
            flow = rng.uniform(0.70, 1.00)
            accel = rng.uniform(1.0, 2.6)
            bottleneck = rng.uniform(0.55, 0.95)
        rows.append(
            {
                "density": density,
                "growth_rate": growth,
                "speed": speed,
                "flow_score": flow,
                "acceleration": accel,
                "bottleneck": bottleneck,
                "risk": RiskLevel.CRITICAL.value,
            }
        )

    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    return df


def train_random_forest(
    dataset_path: Path = DATASET_PATH,
    model_path: Path = RF_MODEL_PATH,
    metrics_path: Path = RF_METRICS_PATH,
) -> dict:
    """Train RandomForestClassifier on the crowd dataset, evaluate, and save artifacts."""
    if not dataset_path.exists():
        generate_training_dataset(output_path=dataset_path)

    data = pd.read_csv(dataset_path)
    X = data[FEATURE_COLUMNS]
    y = data["risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = float(accuracy_score(y_test, y_pred))
    report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=RISK_LABELS).tolist()
    importances = {
        feat: round(float(imp), 4)
        for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
    }

    metrics = {
        "accuracy": round(acc, 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "labels": RISK_LABELS,
        "confusion_matrix": cm,
        "classification_report": report,
        "feature_importances": importances,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


class RiskPredictor:
    """Loads a trained Random Forest model and predicts risk for zone metrics."""

    def __init__(
        self,
        model_path: Path = RF_MODEL_PATH,
        metrics_path: Path = RF_METRICS_PATH,
    ) -> None:
        self.model_path = model_path
        self.metrics_path = metrics_path
        if not self.model_path.exists():
            train_random_forest(model_path=self.model_path, metrics_path=self.metrics_path)
        self.model: RandomForestClassifier = joblib.load(self.model_path)

    def predict(self, metrics: ZoneMetrics) -> RFPrediction:
        """Predict risk category and class probabilities for a single zone."""
        row = pd.DataFrame(
            [
                {
                    "density": metrics.density,
                    "growth_rate": metrics.growth_rate,
                    "speed": metrics.avg_speed,
                    "flow_score": metrics.flow_score,
                    "acceleration": metrics.acceleration,
                    "bottleneck": metrics.bottleneck_indicator,
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        pred_label = str(self.model.predict(row)[0])
        probs_arr = self.model.predict_proba(row)[0]
        probs = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(self.model.classes_, probs_arr)
        }
        return RFPrediction(category=RiskLevel(pred_label), probabilities=probs)

    def load_metrics(self) -> dict | None:
        """Return saved evaluation metrics if available."""
        if self.metrics_path.exists():
            return json.loads(self.metrics_path.read_text(encoding="utf-8"))
        return None


def combine_risk_decisions(
    crowd_rise_cat: RiskLevel,
    rf_cat: RiskLevel,
    policy: str = "conservative",
) -> RiskLevel:
    """Combine CROWD-RISE and Random Forest outputs according to a decision policy.

    Policies:
    - 'conservative': takes the higher severity between CROWD-RISE and Random Forest.
    - 'average': averages severity indices (rounded up on ties).
    - 'rf_primary': uses Random Forest unless CROWD-RISE is CRITICAL.
    """
    if policy == "average":
        avg_sev = (crowd_rise_cat.severity + rf_cat.severity + 1) // 2
        for level in RiskLevel:
            if level.severity == avg_sev:
                return level
    if policy == "rf_primary":
        if crowd_rise_cat == RiskLevel.CRITICAL:
            return RiskLevel.CRITICAL
        return rf_cat
    # Default: conservative (safety-first)
    return crowd_rise_cat if crowd_rise_cat.severity >= rf_cat.severity else rf_cat
