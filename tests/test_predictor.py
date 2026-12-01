"""Automated unit and integration tests for standalone Part 3 Stampede Prediction System."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.predictor import StampedePredictionSystem
from crowdpulse.rf_model import RISK_LABELS
from crowdpulse.surgesense import SURGESENSE_ZONES
from crowdpulse.vision import HistoricalBottleneckMemory


def _build_sample_video_features_df() -> pd.DataFrame:
    """Create a realistic 96-row (16 frames x 6 zones) dataset covering all 4 risk tiers."""
    rows: list[dict[str, float | int | str]] = []
    # Base profiles per zone: (people, density, growth, speed, flow, accel, bottleneck, risk)
    profiles = {
        "zone_1": (5, 0.25, -0.10, 0.90, 0.20, 0.05, 0.06, "LOW"),
        "zone_2": (13, 0.65, 0.35, 0.85, 0.45, 0.25, 0.14, "MODERATE"),
        "zone_3": (7, 0.35, 0.05, 0.70, 0.28, 0.10, 0.08, "LOW"),
        "zone_4": (17, 1.55, 0.85, 1.35, 0.62, 0.55, 0.24, "HIGH"),
        "zone_5": (26, 2.36, 1.20, 0.80, 0.80, -0.40, 0.38, "CRITICAL"),
        "zone_6": (19, 1.73, 0.60, 1.20, 0.65, 0.30, 0.27, "HIGH"),
    }

    for frame_idx in range(1, 17):
        ts = round(frame_idx * 0.267, 3)
        for z in SURGESENSE_ZONES:
            pax, dens, gr, spd, flow, acc, bnk, risk = profiles[z.zone_id]
            step = (frame_idx - 1) * 0.015
            # Vary risk regime smoothly on subset of frames so each class has >= 6 samples
            cur_dens = round(dens + (step if z.zone_id in ("zone_4", "zone_5") else step * 0.3), 4)
            cur_risk = risk
            if z.zone_id == "zone_3" and frame_idx > 4:
                cur_dens = round(0.62 + step * 0.2, 4)
                cur_risk = "MODERATE"
            elif z.zone_id == "zone_1" and frame_idx > 10:
                cur_dens = round(0.58 + step * 0.1, 4)
                cur_risk = "MODERATE"
            elif z.zone_id == "zone_6" and frame_idx >= 11:
                cur_dens = round(2.08 + (frame_idx - 11) * 0.03, 4)
                cur_risk = "CRITICAL"

            rows.append(
                {
                    "frame": frame_idx,
                    "timestamp": ts,
                    "zone_id": z.zone_id,
                    "people_count": int(round(cur_dens * z.area_m2)),
                    "occupancy_pct": round(min(99.0, (cur_dens / 2.2) * 100.0), 1),
                    "density": cur_dens,
                    "growth_rate": gr,
                    "speed": spd,
                    "flow_score": flow,
                    "acceleration": acc,
                    "bottleneck": round(bnk + (0.04 if cur_risk == "CRITICAL" else 0.0), 4),
                    "risk": cur_risk,
                }
            )
    return pd.DataFrame(rows)


def test_predictor_trains_and_evaluates_with_stratified_cv(tmp_path: Path) -> None:
    df = _build_sample_video_features_df()
    system = StampedePredictionSystem(decision_policy="conservative", random_state=42)

    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"
    summary = system.evaluate_and_train(df, model_path=model_path, metrics_path=metrics_path)

    assert model_path.exists()
    assert metrics_path.exists()
    assert summary.n_real_rows == 96
    assert summary.n_anchor_rows == 0
    assert summary.cv_folds == 5
    assert 0.70 <= summary.cv_accuracy_mean <= 1.0
    assert 0.70 <= summary.holdout_accuracy <= 1.0
    assert len(summary.confusion_matrix) == len(RISK_LABELS)
    assert all(len(row) == len(RISK_LABELS) for row in summary.confusion_matrix)
    assert sum(sum(row) for row in summary.confusion_matrix) == 96
    assert abs(sum(summary.feature_importances.values()) - 1.0) < 0.02
    assert 0.0 <= summary.crowd_rise_vs_rf_agreement_pct <= 100.0


def test_predictor_multi_horizon_forecast_and_bounds() -> None:
    df = _build_sample_video_features_df()
    system = StampedePredictionSystem(decision_policy="conservative", random_state=42)
    system.evaluate_and_train(df, model_path=None, metrics_path=None)

    report = system.forecast_zones(
        df,
        source="synthetic_96_rows.csv",
        historical_memory_path=None,
    )

    assert len(report.zones) == len(SURGESENSE_ZONES)
    assert report.frames_evaluated == 16
    assert 0.0 <= report.overall_stampede_prob_pct <= 100.0

    z5 = next(zf for zf in report.zones if zf.zone_id == "zone_5")
    assert z5.current_final_risk == "CRITICAL"
    assert z5.estimated_ttc_min == 0.0

    for zf in report.zones:
        assert [h.horizon_label for h in zf.horizons] == ["+30s", "+1m", "+2m", "+5m"]
        self_label = f"{zf.zone_name} ({zf.subtitle})"
        if "toward " in zf.guard_action:
            assert self_label not in zf.guard_action.split("toward ", 1)[1]
        if "via " in zf.guard_action:
            assert self_label not in zf.guard_action.split("via ", 1)[1]
        assert zf.maintenance_recommendation
        for h in zf.horizons:
            assert 0.0 <= h.stampede_probability_pct <= 100.0
            assert 0.05 <= h.projected_density <= 3.50
            assert 0.0 <= h.crowd_rise_score <= 100.0


def test_predictor_loads_historical_bottleneck_memory(tmp_path: Path) -> None:
    df = _build_sample_video_features_df()
    mem = HistoricalBottleneckMemory(grid_shape=(72, 128))

    # Inject sustained stalled crowd inside Zone 5 polygon (Center Staircase)
    mask = np.zeros((72, 128), dtype=np.uint8)
    z5 = next(z for z in SURGESENSE_ZONES if z.zone_id == "zone_5")
    cv2.fillPoly(mask, [z5.to_pixel_polygon(128, 72)], 255)
    slow_flow = np.full((72, 128), 0.2, dtype=np.float32)
    for _ in range(4):
        mem.record_frame(mask, slow_flow)

    npz_path = tmp_path / "bottleneck_mem.npz"
    mem.save(npz_path)

    system = StampedePredictionSystem(decision_policy="conservative", random_state=42)
    system.evaluate_and_train(df, model_path=None, metrics_path=None)
    report = system.forecast_zones(df, historical_memory_path=npz_path)

    z5_f = next(zf for zf in report.zones if zf.zone_id == "zone_5")
    z1_f = next(zf for zf in report.zones if zf.zone_id == "zone_1")
    assert z5_f.historical_choke_score_pct > 70.0
    assert z1_f.historical_choke_score_pct < 20.0


def test_predictor_generates_png_charts_and_json_report(tmp_path: Path) -> None:
    df = _build_sample_video_features_df()
    system = StampedePredictionSystem(decision_policy="conservative", random_state=42)
    system.evaluate_and_train(df, model_path=None, metrics_path=None)
    report = system.forecast_zones(df, historical_memory_path=None)

    payload = json.dumps(report.to_dict())
    parsed = json.loads(payload)
    assert parsed["overall_risk"] in RISK_LABELS
    assert len(parsed["zones"]) == 6

    fc_png = tmp_path / "forecast_chart.png"
    ev_png = tmp_path / "eval_chart.png"
    out_fc, out_ev = system.generate_visual_charts(
        df, report, forecast_chart_path=fc_png, eval_chart_path=ev_png
    )
    assert out_fc.exists() and out_fc.stat().st_size > 15_000
    assert out_ev.exists() and out_ev.stat().st_size > 15_000
