"""Part 3 — Standalone SurgeSense Stampede Prediction & Multi-Horizon Forecasting System.

Trains and cross-validates the Random Forest risk predictor on YOLOv8-extracted CCTV
zone observations, contrasts non-linear RF decisions against linear CROWD-RISE scores,
incorporates persistent historical bottleneck memory, projects multi-horizon crowd
states (+30s, +1m, +2m, +5m) with calibrated stampede probability & TTC, and renders
analytical visualization plots.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import tempfile

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score,
    train_test_split,
)

from crowdpulse.analytics import ZoneMetrics
from crowdpulse.config import DATA_DIR, MODELS_DIR, RiskLevel
from crowdpulse.crowd_rise import CrowdRiseEngine, CrowdRiseResult
from crowdpulse.rf_model import (
    FEATURE_COLUMNS,
    RISK_LABELS,
    combine_risk_decisions,
    generate_training_dataset,
)
from crowdpulse.surgesense import (
    SURGESENSE_MEMORY_NPZ,
    SURGESENSE_ZONES,
    generate_guard_directive,
)
from crowdpulse.vision import HistoricalBottleneckMemory, PolygonZone

PREDICTOR_MODEL_PATH = MODELS_DIR / "surgesense_predictor_rf.joblib"
PREDICTOR_METRICS_PATH = MODELS_DIR / "surgesense_predictor_metrics.json"
FORECAST_REPORT_PATH = DATA_DIR / "surgesense_forecast_report.json"
FORECAST_CHART_PATH = DATA_DIR / "surgesense_forecast_chart.png"
EVAL_CHART_PATH = DATA_DIR / "surgesense_model_eval.png"

DEFAULT_HORIZONS: tuple[tuple[str, float], ...] = (
    ("+30s", 0.5),
    ("+1m", 1.0),
    ("+2m", 2.0),
    ("+5m", 5.0),
)

_ZONE_COLORS: tuple[str, ...] = (
    "#38bdf8",  # Z1 sky
    "#22c55e",  # Z2 emerald
    "#a855f7",  # Z3 violet
    "#f59e0b",  # Z4 amber
    "#ef4444",  # Z5 crimson
    "#ec4899",  # Z6 pink
)


@dataclass(frozen=True)
class HorizonForecast:
    """Projected crowd metrics, risk tier, and stampede probability at a future horizon."""

    horizon_label: str
    horizon_min: float
    projected_density: float
    projected_occupancy_pct: float
    projected_speed: float
    projected_bottleneck: float
    crowd_rise_score: float
    crowd_rise_category: str
    rf_category: str
    rf_probabilities: dict[str, float]
    final_risk: str
    stampede_probability_pct: float


@dataclass(frozen=True)
class ZoneStampedeForecast:
    """Complete current + multi-horizon stampede risk forecast for one zone."""

    zone_id: str
    zone_name: str
    subtitle: str
    current_people: int
    current_density: float
    current_occupancy_pct: float
    current_crowd_rise: float
    current_rf_risk: str
    current_final_risk: str
    current_stampede_prob_pct: float
    density_trend_per_min: float
    historical_choke_score_pct: float
    estimated_ttc_min: float | None
    horizons: list[HorizonForecast]
    guard_action: str
    maintenance_recommendation: str


@dataclass(frozen=True)
class ModelEvaluationSummary:
    """Stratified cross-validation, holdout, and CROWD-RISE comparison metrics."""

    n_real_rows: int
    n_anchor_rows: int
    class_distribution: dict[str, int]
    cv_folds: int
    cv_accuracy_mean: float
    cv_accuracy_std: float
    holdout_accuracy: float
    labels: list[str]
    confusion_matrix: list[list[int]]
    classification_report: dict
    feature_importances: dict[str, float]
    crowd_rise_vs_rf_agreement_pct: float
    disagreement_examples: list[dict]


@dataclass(frozen=True)
class StampedePredictionReport:
    """Top-level Part 3 prediction report across all venue zones."""

    source: str
    frames_evaluated: int
    decision_policy: str
    overall_stampede_prob_pct: float
    overall_risk: str
    highest_risk_zone: str
    earliest_ttc_min: float | None
    evaluation: ModelEvaluationSummary
    zones: list[ZoneStampedeForecast]
    immediate_alerts: list[str]
    maintenance_plan: list[str]

    def to_dict(self) -> dict:
        """Convert nested dataclasses into a JSON-serializable dictionary."""
        return asdict(self)


def _augment_underrepresented_classes(
    features_df: pd.DataFrame,
    class_counts: dict[str, int],
    min_per_class: int = 6,
    seed: int = 42,
) -> tuple[pd.DataFrame, int]:
    """Ensure every risk class has >= min_per_class samples for Stratified CV."""
    base_df = features_df[FEATURE_COLUMNS + ["risk"]].copy()
    needed = {
        lbl: max(0, min_per_class - class_counts.get(lbl, 0))
        for lbl in RISK_LABELS
        if class_counts.get(lbl, 0) < min_per_class
    }
    if not needed:
        return base_df, 0

    with tempfile.TemporaryDirectory() as tmp_dir:
        synth_df = generate_training_dataset(
            n_samples=240,
            output_path=Path(tmp_dir) / "anchor.csv",
            seed=seed,
        )

    extras: list[pd.DataFrame] = []
    for lbl, count in needed.items():
        subset = synth_df[synth_df["risk"] == lbl].head(count)
        if not subset.empty:
            extras.append(subset[FEATURE_COLUMNS + ["risk"]])

    if not extras:
        return base_df, 0

    combined = pd.concat([base_df, *extras], ignore_index=True)
    return combined, int(len(combined) - len(base_df))


def _build_maintenance_recommendation(
    zone: PolygonZone,
    curr_density: float,
    horizon_5m: HorizonForecast,
    hist_choke_pct: float,
) -> str:
    """Generate preventive engineering/venue maintenance recommendation for a zone."""
    peak_risk = RiskLevel(horizon_5m.final_risk)
    if hist_choke_pct >= 55.0 or (
        peak_risk == RiskLevel.CRITICAL and horizon_5m.projected_bottleneck >= 0.30
    ):
        return (
            f"{zone.name} ({zone.subtitle}): High structural choke score "
            f"({hist_choke_pct:.0f}%) — install center handrail lane dividers, "
            "clear stair/corridor obstructions, and pre-open bypass egress gate."
        )
    if peak_risk in (RiskLevel.CRITICAL, RiskLevel.HIGH) or horizon_5m.projected_density >= 1.5:
        return (
            f"{zone.name} ({zone.subtitle}): Projected sustained load "
            f"({horizon_5m.projected_density:.2f} pax/m2 at +5m) — deploy metered "
            "stanchion buffering and widen upstream feeder signage."
        )
    if curr_density >= 0.65 or hist_choke_pct >= 25.0:
        return (
            f"{zone.name} ({zone.subtitle}): Moderate pinch tendency — inspect floor "
            "surface friction/lighting and designate as relief routing buffer."
        )
    return (
        f"{zone.name} ({zone.subtitle}): Low congestion baseline — keep clear as "
        "primary overflow dispersal corridor."
    )


class StampedePredictionSystem:
    """Standalone RF evaluator, multi-horizon crowd forecaster, and chart generator."""

    def __init__(
        self,
        zones: tuple[PolygonZone, ...] = SURGESENSE_ZONES,
        decision_policy: str = "conservative",
        random_state: int = 42,
    ) -> None:
        self.zones = zones
        self.decision_policy = decision_policy
        self.random_state = random_state
        self.crowd_rise = CrowdRiseEngine()
        self.rf_model: RandomForestClassifier | None = None
        self.evaluation: ModelEvaluationSummary | None = None

    def _evaluate_point(
        self,
        zone: PolygonZone,
        people_count: int,
        density: float,
        growth_rate: float,
        speed: float,
        flow_score: float,
        acceleration: float,
        bottleneck: float,
        hist_choke_pct: float,
    ) -> tuple[CrowdRiseResult, RiskLevel, dict[str, float], RiskLevel, float]:
        """Run CROWD-RISE, Random Forest proba, policy fusion, and stampede probability."""
        if self.rf_model is None:
            raise RuntimeError("Random Forest model is not trained yet.")

        zm = ZoneMetrics(
            zone_id=zone.zone_id,
            zone_name=zone.name,
            people_count=max(0, int(people_count)),
            density=float(density),
            growth_rate=float(growth_rate),
            avg_speed=float(speed),
            avg_direction_deg=0.0,
            flow_score=float(flow_score),
            acceleration=float(acceleration),
            bottleneck_indicator=float(bottleneck),
        )
        cr_res = self.crowd_rise.score(zm)

        row_df = pd.DataFrame(
            [
                {
                    "density": zm.density,
                    "growth_rate": zm.growth_rate,
                    "speed": zm.avg_speed,
                    "flow_score": zm.flow_score,
                    "acceleration": zm.acceleration,
                    "bottleneck": zm.bottleneck_indicator,
                }
            ],
            columns=FEATURE_COLUMNS,
        )
        probs_arr = self.rf_model.predict_proba(row_df)[0]
        rf_probs = {
            str(cls): round(float(prob), 4)
            for cls, prob in zip(self.rf_model.classes_, probs_arr)
        }
        best_idx = int(np.argmax(probs_arr))
        rf_cat = RiskLevel(str(self.rf_model.classes_[best_idx]))
        final_cat = combine_risk_decisions(
            cr_res.category, rf_cat, policy=self.decision_policy
        )
        prob_pct = self._stampede_probability(rf_probs, cr_res.total_score, hist_choke_pct)
        return cr_res, rf_cat, rf_probs, final_cat, prob_pct

    @staticmethod
    def _stampede_probability(
        rf_probs: dict[str, float],
        crowd_rise_score: float,
        hist_choke_pct: float,
    ) -> float:
        """Compute calibrated stampede likelihood [0.0, 100.0] from RF + physics + choke prior."""
        rf_danger = (
            100.0 * rf_probs.get(RiskLevel.CRITICAL.value, 0.0)
            + 52.0 * rf_probs.get(RiskLevel.HIGH.value, 0.0)
            + 16.0 * rf_probs.get(RiskLevel.MODERATE.value, 0.0)
        )
        prob = 0.65 * rf_danger + 0.25 * crowd_rise_score + 0.10 * hist_choke_pct
        return round(float(np.clip(prob, 0.0, 100.0)), 1)

    def _compare_crowd_rise_vs_rf(
        self,
        features_df: pd.DataFrame,
        oof_real_preds: np.ndarray,
    ) -> tuple[float, list[dict]]:
        """Quantify agreement and collect non-linear vs linear disagreement cases."""
        if features_df.empty:
            return 100.0, []

        matches = 0
        disagreements: list[tuple[int, dict]] = []
        for idx, (_, row) in enumerate(features_df.iterrows()):
            zm = ZoneMetrics(
                zone_id=str(row.get("zone_id", "unknown")),
                zone_name=str(row.get("zone_id", "unknown")),
                people_count=int(row.get("people_count", 0)),
                density=float(row["density"]),
                growth_rate=float(row["growth_rate"]),
                avg_speed=float(row["speed"]),
                avg_direction_deg=0.0,
                flow_score=float(row["flow_score"]),
                acceleration=float(row["acceleration"]),
                bottleneck_indicator=float(row["bottleneck"]),
            )
            cr_res = self.crowd_rise.score(zm)
            rf_lbl = str(oof_real_preds[idx])
            if cr_res.category.value == rf_lbl:
                matches += 1
                continue

            rf_sev = RiskLevel(rf_lbl).severity
            cr_sev = cr_res.category.severity
            if rf_sev > cr_sev and float(row["growth_rate"]) <= 0.2:
                reason = (
                    "High-density stagnant/bottleneck regime lowers linear CROWD-RISE growth "
                    "term while RF flags sustained crowd pressure."
                )
            elif rf_sev > cr_sev:
                reason = (
                    "RF learned higher risk boundary from combined density, flow disorder, "
                    "and bottleneck features."
                )
            else:
                reason = (
                    "Transient surge spike raised CROWD-RISE linear sum above RF regime split."
                )

            priority = 0 if rf_sev > cr_sev else 1
            disagreements.append(
                (
                    priority,
                    {
                        "frame": int(row.get("frame", idx + 1)),
                        "zone_id": str(row.get("zone_id", "unknown")),
                        "density": round(float(row["density"]), 3),
                        "growth_rate": round(float(row["growth_rate"]), 3),
                        "bottleneck": round(float(row["bottleneck"]), 3),
                        "crowd_rise_score": round(float(cr_res.total_score), 1),
                        "crowd_rise_cat": cr_res.category.value,
                        "rf_cat": rf_lbl,
                        "reason": reason,
                    },
                )
            )

        agreement_pct = round((matches / len(features_df)) * 100.0, 2)
        disagreements.sort(key=lambda item: (item[0], -item[1]["density"]))
        return agreement_pct, [item[1] for item in disagreements[:5]]

    def evaluate_and_train(
        self,
        features_df: pd.DataFrame,
        model_path: Path | None = PREDICTOR_MODEL_PATH,
        metrics_path: Path | None = PREDICTOR_METRICS_PATH,
    ) -> ModelEvaluationSummary:
        """Validate RF via Stratified K-Fold CV + holdout split and compare with CROWD-RISE."""
        required_cols = set(FEATURE_COLUMNS) | {"risk"}
        missing = required_cols - set(features_df.columns)
        if missing:
            raise ValueError(f"Missing required feature columns: {sorted(missing)}")

        n_real_rows = int(len(features_df))
        class_counts = {lbl: int((features_df["risk"] == lbl).sum()) for lbl in RISK_LABELS}
        min_count = min(class_counts.values())

        if min_count >= 5:
            train_df = features_df[FEATURE_COLUMNS + ["risk"]].copy()
            n_anchor_rows = 0
        else:
            train_df, n_anchor_rows = _augment_underrepresented_classes(
                features_df, class_counts, min_per_class=6, seed=self.random_state
            )

        X = train_df[FEATURE_COLUMNS]
        y = train_df["risk"].astype(str)

        cv_folds = min(5, int(y.value_counts().min()))
        skf = StratifiedKFold(
            n_splits=cv_folds, shuffle=True, random_state=self.random_state
        )
        base_clf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=self.random_state,
        )

        cv_scores = cross_val_score(base_clf, X, y, cv=skf, scoring="accuracy")
        oof_pred = cross_val_predict(base_clf, X, y, cv=skf)

        cm = confusion_matrix(y, oof_pred, labels=RISK_LABELS).tolist()
        cls_report = classification_report(
            y, oof_pred, labels=RISK_LABELS, output_dict=True, zero_division=0
        )

        test_frac = max(0.20, len(RISK_LABELS) / max(len(train_df), 1))
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=min(test_frac, 0.40), stratify=y, random_state=self.random_state
        )
        holdout_clf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=self.random_state,
        )
        holdout_clf.fit(X_tr, y_tr)
        holdout_acc = float(accuracy_score(y_te, holdout_clf.predict(X_te)))

        agreement_pct, examples = self._compare_crowd_rise_vs_rf(
            features_df, oof_pred[:n_real_rows]
        )

        final_clf = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=self.random_state,
        )
        final_clf.fit(X, y)
        self.rf_model = final_clf

        importances = {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURE_COLUMNS, final_clf.feature_importances_)
        }

        summary = ModelEvaluationSummary(
            n_real_rows=n_real_rows,
            n_anchor_rows=n_anchor_rows,
            class_distribution=class_counts,
            cv_folds=cv_folds,
            cv_accuracy_mean=round(float(np.mean(cv_scores)), 4),
            cv_accuracy_std=round(float(np.std(cv_scores)), 4),
            holdout_accuracy=round(holdout_acc, 4),
            labels=list(RISK_LABELS),
            confusion_matrix=cm,
            classification_report=cls_report,
            feature_importances=importances,
            crowd_rise_vs_rf_agreement_pct=agreement_pct,
            disagreement_examples=examples,
        )
        self.evaluation = summary

        if model_path is not None:
            model_path.parent.mkdir(parents=True, exist_ok=True)
            joblib.dump(self.rf_model, model_path)
        if metrics_path is not None:
            metrics_path.parent.mkdir(parents=True, exist_ok=True)
            metrics_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
        return summary

    def _zone_historical_choke_scores(
        self,
        features_df: pd.DataFrame,
        historical_memory_path: Path | None,
    ) -> dict[str, float]:
        """Compute [0, 100] historical choke prior per zone from .npz memory or feature history."""
        scores: dict[str, float] = {}
        if historical_memory_path is not None and historical_memory_path.exists():
            mem = HistoricalBottleneckMemory.load(historical_memory_path)
            norm_map = mem.normalized_map()
            gh, gw = norm_map.shape
            for zone in self.zones:
                mask = np.zeros((gh, gw), dtype=np.uint8)
                poly = zone.to_pixel_polygon(gw, gh)
                cv2.fillPoly(mask, [poly], 255)
                vals = norm_map[mask > 0]
                scores[zone.zone_id] = (
                    round(float(np.mean(vals) * 100.0), 1) if vals.size > 0 else 0.0
                )
            return scores

        for zone in self.zones:
            zdf = features_df[features_df["zone_id"] == zone.zone_id]
            scores[zone.zone_id] = (
                round(float(zdf["bottleneck"].mean() * 100.0), 1)
                if not zdf.empty
                else 0.0
            )
        return scores

    def _compute_zone_ttc(
        self,
        curr_density: float,
        curr_cr_score: float,
        curr_final: RiskLevel,
        rate_per_min: float,
        horizons: list[HorizonForecast],
    ) -> float | None:
        """Estimate minutes until a zone crosses into CRITICAL stampede danger."""
        if (
            curr_final == RiskLevel.CRITICAL
            or curr_density >= 2.0
            or curr_cr_score > 80.0
        ):
            return 0.0

        prev_t = 0.0
        prev_d = curr_density
        for h in horizons:
            if (
                h.final_risk == RiskLevel.CRITICAL.value
                or h.projected_density >= 2.0
                or h.crowd_rise_score > 80.0
            ):
                if h.projected_density >= 2.0 and h.projected_density > prev_d:
                    frac = np.clip((2.0 - prev_d) / (h.projected_density - prev_d), 0.0, 1.0)
                    return round(float(prev_t + frac * (h.horizon_min - prev_t)), 2)
                return round(float(h.horizon_min), 2)
            prev_t = h.horizon_min
            prev_d = h.projected_density

        if rate_per_min > 0.02 and curr_density < 2.0:
            est = (2.0 - curr_density) / rate_per_min
            if 0.0 < est <= 15.0:
                return round(float(est), 2)
        return None

    def forecast_zones(
        self,
        features_df: pd.DataFrame,
        source: str = "surgesense_video_features.csv",
        historical_memory_path: Path | None = SURGESENSE_MEMORY_NPZ,
        horizons: tuple[tuple[str, float], ...] = DEFAULT_HORIZONS,
    ) -> StampedePredictionReport:
        """Project current & future (+30s..+5m) stampede risk across all configured zones."""
        if self.rf_model is None or self.evaluation is None:
            self.evaluate_and_train(features_df)

        choke_scores = self._zone_historical_choke_scores(
            features_df, historical_memory_path
        )
        tau_min = 3.0
        raw_drafts: list[dict] = []

        for zone in self.zones:
            zdf = features_df[features_df["zone_id"] == zone.zone_id].sort_values("frame")
            if zdf.empty:
                continue

            recent = zdf.tail(min(3, len(zdf)))
            curr_people = int(zdf.iloc[-1]["people_count"])
            curr_density = float(recent["density"].mean())
            curr_occ = float(recent["occupancy_pct"].mean())
            curr_growth = float(recent["growth_rate"].mean())
            curr_speed = float(recent["speed"].mean())
            curr_flow = float(recent["flow_score"].mean())
            curr_accel = float(recent["acceleration"].mean())
            curr_bottleneck = float(recent["bottleneck"].mean())
            hist_choke = choke_scores.get(zone.zone_id, 0.0)

            timestamps = zdf["timestamp"].to_numpy(dtype=float)
            densities = zdf["density"].to_numpy(dtype=float)
            time_span_sec = float(timestamps[-1] - timestamps[0]) if len(timestamps) >= 2 else 0.0
            if len(zdf) >= 2 and time_span_sec > 1e-3:
                raw_slope_per_sec = float(np.polyfit(timestamps, densities, 1)[0])
                # Damped extrapolation keeps 4s CCTV snippets physically bounded at +5m
                clip_scale = max(0.12, min(1.0, time_span_sec / 30.0))
                rate_per_min = float(
                    np.clip(raw_slope_per_sec * 60.0 * clip_scale, -0.35, 0.45)
                )
            else:
                rate_per_min = 0.0

            curr_cr, curr_rf, _, curr_final, curr_prob = self._evaluate_point(
                zone=zone,
                people_count=curr_people,
                density=curr_density,
                growth_rate=curr_growth,
                speed=curr_speed,
                flow_score=curr_flow,
                acceleration=curr_accel,
                bottleneck=curr_bottleneck,
                hist_choke_pct=hist_choke,
            )

            horizon_list: list[HorizonForecast] = []
            for label, h_min in horizons:
                t_eff = tau_min * (1.0 - math.exp(-h_min / tau_min))
                proj_density = float(
                    np.clip(curr_density + rate_per_min * t_eff, 0.05, 3.50)
                )
                delta_d = proj_density - curr_density
                proj_occ = float(np.clip(curr_occ + (delta_d / 2.2) * 100.0, 0.0, 100.0))
                proj_growth = float(
                    np.clip(
                        (rate_per_min * zone.area_m2 / 60.0) * math.exp(-h_min / tau_min),
                        -3.0,
                        4.0,
                    )
                )
                speed_factor = max(0.20, 1.0 - 0.25 * max(delta_d, 0.0))
                proj_speed = float(np.clip(curr_speed * speed_factor, 0.12, 3.5))
                proj_flow = float(
                    np.clip(
                        curr_flow + 0.18 * max(delta_d, 0.0) - 0.10 * max(-delta_d, 0.0),
                        0.0,
                        1.0,
                    )
                )
                proj_bottleneck = float(
                    np.clip(
                        curr_bottleneck
                        + 0.22 * max(delta_d, 0.0)
                        + 0.05 * (hist_choke / 100.0) * (t_eff / tau_min)
                        - 0.12 * max(-delta_d, 0.0),
                        0.0,
                        1.0,
                    )
                )
                proj_accel = float(
                    np.clip(curr_accel * math.exp(-h_min / 1.5), -2.5, 2.5)
                )

                proj_people = int(round(proj_density * zone.area_m2))
                h_cr, h_rf, h_probs, h_final, h_prob = self._evaluate_point(
                    zone=zone,
                    people_count=proj_people,
                    density=proj_density,
                    growth_rate=proj_growth,
                    speed=proj_speed,
                    flow_score=proj_flow,
                    acceleration=proj_accel,
                    bottleneck=proj_bottleneck,
                    hist_choke_pct=hist_choke,
                )
                horizon_list.append(
                    HorizonForecast(
                        horizon_label=label,
                        horizon_min=round(float(h_min), 2),
                        projected_density=round(proj_density, 3),
                        projected_occupancy_pct=round(proj_occ, 1),
                        projected_speed=round(proj_speed, 3),
                        projected_bottleneck=round(proj_bottleneck, 3),
                        crowd_rise_score=round(float(h_cr.total_score), 1),
                        crowd_rise_category=h_cr.category.value,
                        rf_category=h_rf.value,
                        rf_probabilities=h_probs,
                        final_risk=h_final.value,
                        stampede_probability_pct=h_prob,
                    )
                )

            ttc_min = self._compute_zone_ttc(
                curr_density=curr_density,
                curr_cr_score=curr_cr.total_score,
                curr_final=curr_final,
                rate_per_min=rate_per_min,
                horizons=horizon_list,
            )

            raw_drafts.append(
                {
                    "zone": zone,
                    "curr_people": curr_people,
                    "curr_density": round(curr_density, 3),
                    "curr_occ": round(curr_occ, 1),
                    "curr_cr_score": round(float(curr_cr.total_score), 1),
                    "curr_rf": curr_rf,
                    "curr_final": curr_final,
                    "curr_prob": curr_prob,
                    "curr_bottleneck": curr_bottleneck,
                    "rate_per_min": round(rate_per_min, 3),
                    "hist_choke": hist_choke,
                    "ttc_min": ttc_min,
                    "horizons": horizon_list,
                }
            )

        zone_forecasts: list[ZoneStampedeForecast] = []
        for draft in raw_drafts:
            z = draft["zone"]
            others = [d for d in raw_drafts if d["zone"].zone_id != z.zone_id]
            safest = (
                min(
                    others,
                    key=lambda d: (d["curr_prob"], d["curr_density"]),
                )
                if others
                else draft
            )
            safest_label = f"{safest['zone'].name} ({safest['zone'].subtitle})"

            h2m = next(
                (h for h in draft["horizons"] if h.horizon_label == "+2m"),
                draft["horizons"][-1],
            )
            h5m = draft["horizons"][-1]
            h2m_risk = RiskLevel(h2m.final_risk)
            peak_risk = (
                h2m_risk
                if h2m_risk.severity > draft["curr_final"].severity
                else draft["curr_final"]
            )
            guard_action = generate_guard_directive(
                zone_name=f"{z.name} ({z.subtitle})",
                final_risk=peak_risk,
                people_count=draft["curr_people"],
                occupancy_pct=draft["curr_occ"],
                bottleneck=(
                    draft["curr_bottleneck"] >= 0.25 or draft["hist_choke"] >= 45.0
                ),
                safest_zone_name=safest_label,
            )
            if (
                h2m_risk.severity > draft["curr_final"].severity
                and draft["ttc_min"] is not None
            ):
                guard_action += (
                    f" [Pre-emptive +2m escalation warning; TTC {draft['ttc_min']:.2f}m]"
                )

            maint = _build_maintenance_recommendation(
                zone=z,
                curr_density=draft["curr_density"],
                horizon_5m=h5m,
                hist_choke_pct=draft["hist_choke"],
            )

            zone_forecasts.append(
                ZoneStampedeForecast(
                    zone_id=z.zone_id,
                    zone_name=z.name,
                    subtitle=z.subtitle,
                    current_people=draft["curr_people"],
                    current_density=draft["curr_density"],
                    current_occupancy_pct=draft["curr_occ"],
                    current_crowd_rise=draft["curr_cr_score"],
                    current_rf_risk=draft["curr_rf"].value,
                    current_final_risk=draft["curr_final"].value,
                    current_stampede_prob_pct=draft["curr_prob"],
                    density_trend_per_min=draft["rate_per_min"],
                    historical_choke_score_pct=draft["hist_choke"],
                    estimated_ttc_min=draft["ttc_min"],
                    horizons=draft["horizons"],
                    guard_action=guard_action,
                    maintenance_recommendation=maint,
                )
            )

        if not zone_forecasts:
            raise ValueError("No matching zone observations found in features_df.")

        peak_probs = [
            max(
                zf.current_stampede_prob_pct,
                next(
                    (h.stampede_probability_pct for h in zf.horizons if h.horizon_label == "+2m"),
                    zf.current_stampede_prob_pct,
                ),
            )
            for zf in zone_forecasts
        ]
        overall_prob = round(float(max(peak_probs)), 1)
        highest_zone = max(
            zone_forecasts,
            key=lambda zf: (zf.current_stampede_prob_pct, zf.current_density),
        )
        overall_risk_lvl = max(
            (RiskLevel(zf.current_final_risk) for zf in zone_forecasts),
            key=lambda r: r.severity,
        )
        ttcs = [zf.estimated_ttc_min for zf in zone_forecasts if zf.estimated_ttc_min is not None]
        earliest_ttc = min(ttcs) if ttcs else None

        sorted_alerts = sorted(
            [
                zf
                for zf in zone_forecasts
                if RiskLevel(zf.current_final_risk).severity >= RiskLevel.HIGH.severity
                or zf.current_stampede_prob_pct >= 50.0
            ],
            key=lambda zf: zf.current_stampede_prob_pct,
            reverse=True,
        )
        immediate_alerts = [zf.guard_action for zf in sorted_alerts]
        if not immediate_alerts:
            immediate_alerts = ["All zones within normal crowd bounds; routine monitoring active."]

        maintenance_plan = list(
            dict.fromkeys(zf.maintenance_recommendation for zf in zone_forecasts)
        )

        frames_eval = (
            int(features_df["frame"].nunique())
            if "frame" in features_df.columns
            else int(len(features_df) // max(len(zone_forecasts), 1))
        )
        assert self.evaluation is not None
        return StampedePredictionReport(
            source=source,
            frames_evaluated=frames_eval,
            decision_policy=self.decision_policy,
            overall_stampede_prob_pct=overall_prob,
            overall_risk=overall_risk_lvl.value,
            highest_risk_zone=f"{highest_zone.zone_name} ({highest_zone.subtitle})",
            earliest_ttc_min=earliest_ttc,
            evaluation=self.evaluation,
            zones=zone_forecasts,
            immediate_alerts=immediate_alerts,
            maintenance_plan=maintenance_plan,
        )

    def generate_visual_charts(
        self,
        features_df: pd.DataFrame,
        report: StampedePredictionReport,
        forecast_chart_path: Path = FORECAST_CHART_PATH,
        eval_chart_path: Path = EVAL_CHART_PATH,
    ) -> tuple[Path, Path]:
        """Render forecast timeline PNG and RF evaluation/zone-probability PNG."""
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        forecast_chart_path.parent.mkdir(parents=True, exist_ok=True)
        eval_chart_path.parent.mkdir(parents=True, exist_ok=True)

        bg_fig = "#0b1220"
        bg_ax = "#111a2e"
        grid_col = "#2b3954"
        text_col = "#e2e8f0"

        # ── Chart 1: Observed + Multi-Horizon Forecast Timeline ─────────────────
        fig1, (ax_dens, ax_prob) = plt.subplots(
            1, 2, figsize=(14.5, 6.2), dpi=150, facecolor=bg_fig
        )
        fig1.suptitle(
            f"SurgeSense AI — Multi-Horizon Stampede Forecast ({report.overall_risk} | "
            f"Peak Stampede Prob: {report.overall_stampede_prob_pct:.1f}%)",
            color=text_col,
            fontsize=13.5,
            fontweight="bold",
            y=0.97,
        )

        for ax in (ax_dens, ax_prob):
            ax.set_facecolor(bg_ax)
            ax.tick_params(colors=text_col, labelsize=9)
            for spine in ax.spines.values():
                spine.set_color(grid_col)
            ax.grid(True, linestyle="--", alpha=0.45, color=grid_col)

        # Left subplot: Observed density window [-0.5m..0m] + dashed projections [+0.5m..+5m]
        ax_dens.axhspan(1.2, 2.0, color="#f97316", alpha=0.10)
        ax_dens.axhspan(2.0, 3.6, color="#ef4444", alpha=0.13)
        ax_dens.axhline(1.2, color="#f97316", linestyle=":", linewidth=1.1, alpha=0.8)
        ax_dens.axhline(2.0, color="#ef4444", linestyle="--", linewidth=1.2, alpha=0.85)
        ax_dens.axvline(0.0, color="#cbd5e1", linestyle="--", linewidth=1.2, alpha=0.85)
        ax_dens.text(
            0.08, 3.35, "NOW -> FORECAST", color="#cbd5e1", fontsize=8.5, fontweight="bold"
        )

        max_d = 2.6
        for idx, zf in enumerate(report.zones):
            col = _ZONE_COLORS[idx % len(_ZONE_COLORS)]
            zdf = features_df[features_df["zone_id"] == zf.zone_id].sort_values("frame")
            label_txt = f"{zf.zone_name}: {zf.subtitle}"

            if not zdf.empty:
                ts = zdf["timestamp"].to_numpy(dtype=float)
                span = max(float(ts[-1] - ts[0]), 1e-3)
                # Map observed snippet proportionally into [-0.5m, 0m] before NOW
                x_obs = -0.5 * (ts[-1] - ts) / span
                y_obs = zdf["density"].to_numpy(dtype=float)
                ax_dens.plot(x_obs, y_obs, color=col, linewidth=1.8, alpha=0.9)
                max_d = max(max_d, float(np.max(y_obs)))

            x_proj = [0.0] + [h.horizon_min for h in zf.horizons]
            y_proj = [zf.current_density] + [h.projected_density for h in zf.horizons]
            max_d = max(max_d, float(max(y_proj)))
            ax_dens.plot(
                x_proj,
                y_proj,
                color=col,
                linewidth=2.1,
                linestyle="--",
                marker="o",
                markersize=4.5,
                label=label_txt,
            )

        ax_dens.set_xlim(-0.6, 5.25)
        ax_dens.set_ylim(0.0, max(3.55, max_d + 0.25))
        ax_dens.set_title("Observed & Projected Density (pax/m2)", color=text_col, fontsize=11, fontweight="bold")
        ax_dens.set_xlabel("Time Relative to Latest CCTV Frame (minutes)", color=text_col, fontsize=9.5)
        ax_dens.set_ylabel("Crowd Density (pax/m2)", color=text_col, fontsize=9.5)

        # Right subplot: Multi-Horizon Stampede Probability (%) across discrete ticks
        x_labels = ["Now"] + [h.horizon_label for h in report.zones[0].horizons]
        x_idx = np.arange(len(x_labels))
        ax_prob.axhline(50.0, color="#f97316", linestyle=":", linewidth=1.2, label="HIGH Alert (50%)")
        ax_prob.axhline(75.0, color="#ef4444", linestyle="--", linewidth=1.3, label="CRITICAL Risk (75%)")

        for idx, zf in enumerate(report.zones):
            col = _ZONE_COLORS[idx % len(_ZONE_COLORS)]
            probs = [zf.current_stampede_prob_pct] + [
                h.stampede_probability_pct for h in zf.horizons
            ]
            ax_prob.plot(
                x_idx,
                probs,
                color=col,
                linewidth=2.2,
                marker="s",
                markersize=5.0,
                label=f"{zf.zone_name} ({probs[0]:.0f}% -> {probs[-1]:.0f}%)",
            )

        ax_prob.set_xticks(x_idx)
        ax_prob.set_xticklabels(x_labels)
        ax_prob.set_ylim(0.0, 108.0)
        ax_prob.set_title("Stampede Probability Trajectory (%)", color=text_col, fontsize=11, fontweight="bold")
        ax_prob.set_xlabel("Forecast Horizon", color=text_col, fontsize=9.5)
        ax_prob.set_ylabel("Stampede Probability (%)", color=text_col, fontsize=9.5)
        ax_prob.legend(
            loc="upper left",
            bbox_to_anchor=(1.02, 1.0),
            fontsize=8.3,
            facecolor="#0f172a",
            edgecolor=grid_col,
            labelcolor=text_col,
        )

        # Shared zone legend centered beneath plots
        handles, labels = ax_dens.get_legend_handles_labels()
        fig1.legend(
            handles,
            labels,
            loc="lower center",
            ncol=3,
            fontsize=8.5,
            facecolor="#0f172a",
            edgecolor=grid_col,
            labelcolor=text_col,
            bbox_to_anchor=(0.45, 0.01),
        )
        fig1.subplots_adjust(left=0.06, right=0.80, top=0.87, bottom=0.19, wspace=0.22)
        fig1.savefig(forecast_chart_path, dpi=150, facecolor=bg_fig)
        plt.close(fig1)

        # ── Chart 2: RF Evaluation + Feature Importances + Zone Now vs +2m ─────
        ev = report.evaluation
        fig2, (ax_cm, ax_fi, ax_bar) = plt.subplots(
            1, 3, figsize=(15.5, 5.4), dpi=150, facecolor=bg_fig
        )
        fig2.suptitle(
            f"SurgeSense AI — Random Forest Evaluation & Risk Attribution "
            f"({ev.cv_folds}-Fold CV: {ev.cv_accuracy_mean*100:.1f}% ± {ev.cv_accuracy_std*100:.1f}% | "
            f"Holdout: {ev.holdout_accuracy*100:.1f}% | CR Agreement: {ev.crowd_rise_vs_rf_agreement_pct:.1f}%)",
            color=text_col,
            fontsize=12.5,
            fontweight="bold",
            y=0.97,
        )

        for ax in (ax_cm, ax_fi, ax_bar):
            ax.set_facecolor(bg_ax)
            ax.tick_params(colors=text_col, labelsize=8.5)
            for spine in ax.spines.values():
                spine.set_color(grid_col)

        # Panel 1: 4x4 Confusion Matrix
        cm_arr = np.array(ev.confusion_matrix, dtype=int)
        short_lbls = ["LOW", "MOD", "HIGH", "CRIT"]
        ax_cm.imshow(cm_arr, cmap="Blues", aspect="auto")
        ax_cm.set_xticks(range(len(short_lbls)))
        ax_cm.set_xticklabels(short_lbls)
        ax_cm.set_yticks(range(len(short_lbls)))
        ax_cm.set_yticklabels(short_lbls)
        ax_cm.set_xlabel("Predicted Risk (OOF CV)", color=text_col, fontsize=9)
        ax_cm.set_ylabel("Actual Regime", color=text_col, fontsize=9)
        ax_cm.set_title("4-Class Confusion Matrix", color=text_col, fontsize=10.5, fontweight="bold")
        thresh = cm_arr.max() * 0.5 if cm_arr.size else 0
        for r in range(cm_arr.shape[0]):
            for c in range(cm_arr.shape[1]):
                val = int(cm_arr[r, c])
                ax_cm.text(
                    c,
                    r,
                    str(val),
                    ha="center",
                    va="center",
                    color="#f8fafc" if val > thresh else "#0f172a",
                    fontsize=10.5,
                    fontweight="bold",
                )

        # Panel 2: Feature Importances
        sorted_fi = sorted(ev.feature_importances.items(), key=lambda kv: kv[1])
        fi_names = [k.replace("_", " ").title() for k, _ in sorted_fi]
        fi_vals = [v * 100.0 for _, v in sorted_fi]
        y_pos = np.arange(len(fi_names))
        bars = ax_fi.barh(y_pos, fi_vals, color="#38bdf8", height=0.58)
        ax_fi.set_yticks(y_pos)
        ax_fi.set_yticklabels(fi_names)
        ax_fi.set_xlim(0.0, max(fi_vals or [10.0]) * 1.25)
        ax_fi.set_xlabel("Importance (%)", color=text_col, fontsize=9)
        ax_fi.set_title("RF Feature Importances", color=text_col, fontsize=10.5, fontweight="bold")
        ax_fi.grid(True, axis="x", linestyle="--", alpha=0.4, color=grid_col)
        for bar, val in zip(bars, fi_vals):
            ax_fi.text(
                val + 0.8,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.1f}%",
                va="center",
                color=text_col,
                fontsize=8.5,
                fontweight="bold",
            )

        # Panel 3: Zone Stampede Probability Now vs +2m
        short_sub_map = {
            "Upper-Left Hall": "Hall L",
            "Upper-Center Hall": "Hall C",
            "Upper-Right Doors": "Doors R",
            "Left Staircase": "Stair L",
            "Center Staircase": "Stair C",
            "Right Exit Lane": "Exit R",
        }
        z_short = [
            f"Z{i+1}\n{short_sub_map.get(zf.subtitle, zf.subtitle[:7])}"
            for i, zf in enumerate(report.zones)
        ]
        now_p = [zf.current_stampede_prob_pct for zf in report.zones]
        p2m = [
            next(
                (h.stampede_probability_pct for h in zf.horizons if h.horizon_label == "+2m"),
                zf.current_stampede_prob_pct,
            )
            for zf in report.zones
        ]
        zx = np.arange(len(z_short))
        w = 0.36
        b1 = ax_bar.bar(zx - w / 2, now_p, width=w, color="#38bdf8", label="Now")
        b2 = ax_bar.bar(zx + w / 2, p2m, width=w, color="#f97316", label="+2m Forecast")
        ax_bar.axhline(75.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Critical (75%)")
        ax_bar.set_xticks(zx)
        ax_bar.set_xticklabels(z_short, fontsize=8)
        ax_bar.set_ylim(0.0, 114.0)
        ax_bar.set_ylabel("Stampede Probability (%)", color=text_col, fontsize=9)
        ax_bar.set_title("Zone Probability: Now vs +2m", color=text_col, fontsize=10.5, fontweight="bold")
        ax_bar.grid(True, axis="y", linestyle="--", alpha=0.4, color=grid_col)
        ax_bar.legend(
            loc="upper left",
            fontsize=8,
            facecolor="#0f172a",
            edgecolor=grid_col,
            labelcolor=text_col,
        )
        for bar in list(b1) + list(b2):
            h_val = bar.get_height()
            ax_bar.text(
                bar.get_x() + bar.get_width() / 2.0,
                h_val + 1.8,
                f"{h_val:.0f}%",
                ha="center",
                va="bottom",
                color=text_col,
                fontsize=7.3,
            )

        fig2.subplots_adjust(left=0.055, right=0.985, top=0.84, bottom=0.14, wspace=0.32)
        fig2.savefig(eval_chart_path, dpi=150, facecolor=bg_fig)
        plt.close(fig2)
        return forecast_chart_path, eval_chart_path
