"""Unit and integration tests for CrowdPulse."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.analytics import CrowdAnalyzer, Detection, ZoneMetrics
from crowdpulse.config import RiskLevel, ZoneConfig
from crowdpulse.crowd_rise import CrowdRiseEngine
from crowdpulse.detector import SyntheticCrowdSimulator
from crowdpulse.heatmap import HeatmapGenerator
from crowdpulse.pipeline import CrowdPulsePipeline
from crowdpulse.rf_model import (
    RiskPredictor,
    combine_risk_decisions,
    generate_training_dataset,
    train_random_forest,
)


def test_crowd_analyzer_formulas() -> None:
    zone = ZoneConfig("z1", "Test Zone", 0.0, 0.0, 1.0, 1.0, area_m2=10.0)
    analyzer = CrowdAnalyzer(zones=(zone,), px_per_meter=10.0)

    # Frame 1 at t=1.0s: 2 people
    dets1 = [
        Detection(track_id=1, bbox=(0.0, 0.0, 20.0, 20.0)),  # center (10, 10)
        Detection(track_id=2, bbox=(40.0, 40.0, 60.0, 60.0)),  # center (50, 50)
    ]
    zm1, _ = analyzer.update(dets1, frame_width=200, frame_height=200, timestamp=1.0)
    assert zm1[0].people_count == 2
    assert zm1[0].density == pytest.approx(0.2)  # 2 / 10.0

    # Frame 2 at t=2.0s: person 1 moves +30px in x (+3m in 1s -> 3 m/s), plus 2 new people -> N=4
    dets2 = [
        Detection(track_id=1, bbox=(30.0, 0.0, 50.0, 20.0)),  # center (40, 10)
        Detection(track_id=2, bbox=(40.0, 40.0, 60.0, 60.0)),  # center (50, 50), speed 0
        Detection(track_id=3, bbox=(80.0, 80.0, 100.0, 100.0)),
        Detection(track_id=4, bbox=(100.0, 100.0, 120.0, 120.0)),
    ]
    zm2, kin2 = analyzer.update(dets2, frame_width=200, frame_height=200, timestamp=2.0)
    assert zm2[0].people_count == 4
    assert zm2[0].density == pytest.approx(0.4)
    assert zm2[0].growth_rate == pytest.approx(2.0)  # (4 - 2) / 1.0s

    k1 = next(k for k in kin2 if k.track_id == 1)
    assert k1.speed == pytest.approx(3.0)
    assert k1.direction_rad == pytest.approx(0.0)


def test_crowd_rise_scoring_and_categories() -> None:
    engine = CrowdRiseEngine()
    assert engine.categorize(15.0) == RiskLevel.LOW
    assert engine.categorize(45.0) == RiskLevel.MODERATE
    assert engine.categorize(70.0) == RiskLevel.HIGH
    assert engine.categorize(90.0) == RiskLevel.CRITICAL

    low_metrics = ZoneMetrics("z", "Z", 2, 0.1, 0.0, 1.0, 0.0, 0.05, 0.0, 0.0)
    low_res = engine.score(low_metrics)
    assert 0.0 <= low_res.total_score <= 30.0
    assert low_res.category == RiskLevel.LOW

    crit_metrics = ZoneMetrics("z", "Z", 60, 2.5, 3.0, 2.5, 45.0, 0.95, 2.0, 0.95)
    crit_res = engine.score(crit_metrics)
    assert crit_res.total_score >= 81.0
    assert crit_res.category == RiskLevel.CRITICAL


def test_random_forest_training_and_prediction(tmp_path: Path) -> None:
    ds_path = tmp_path / "dataset.csv"
    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"

    df = generate_training_dataset(n_samples=800, output_path=ds_path, seed=123)
    assert len(df) == 800
    assert ds_path.exists()

    metrics = train_random_forest(
        dataset_path=ds_path, model_path=model_path, metrics_path=metrics_path
    )
    assert metrics["accuracy"] >= 0.80
    assert model_path.exists()

    predictor = RiskPredictor(model_path=model_path, metrics_path=metrics_path)
    low_pred = predictor.predict(ZoneMetrics("z", "Z", 3, 0.2, 0.1, 1.0, 0.0, 0.1, 0.0, 0.05))
    assert low_pred.category == RiskLevel.LOW

    crit_pred = predictor.predict(ZoneMetrics("z", "Z", 55, 2.6, 2.5, 0.15, 0.0, 0.85, -0.5, 0.90))
    assert crit_pred.category == RiskLevel.CRITICAL
    assert sum(crit_pred.probabilities.values()) == pytest.approx(1.0, abs=1e-2)


def test_combine_risk_decisions() -> None:
    assert combine_risk_decisions(RiskLevel.LOW, RiskLevel.HIGH, "conservative") == RiskLevel.HIGH
    assert combine_risk_decisions(RiskLevel.CRITICAL, RiskLevel.LOW, "rf_primary") == RiskLevel.CRITICAL
    assert combine_risk_decisions(RiskLevel.MODERATE, RiskLevel.LOW, "rf_primary") == RiskLevel.LOW


def test_heatmap_generator() -> None:
    hm = HeatmapGenerator(grid_rows=18, grid_cols=24, window_size=5)
    dets = [Detection(track_id=1, bbox=(100.0, 100.0, 140.0, 160.0))]
    grid = hm.update(dets, frame_width=480, frame_height=360)
    assert grid.shape == (18, 24)
    assert float(np.max(grid)) > 0.0

    frame = np.zeros((360, 480, 3), dtype=np.uint8)
    overlay = hm.render_overlay(frame, grid)
    assert overlay.shape == frame.shape

    fig = hm.render_figure(grid)
    plt.close(fig)


def test_end_to_end_pipeline_simulation(tmp_path: Path) -> None:
    # Ensure model is trained in default location or via RiskPredictor
    pipeline = CrowdPulsePipeline(decision_policy="conservative")
    sim_surge = SyntheticCrowdSimulator(scenario="surge", seed=7)

    last_res = None
    for idx in range(25):
        frame_bgr, dets = sim_surge.step(dt=0.25)
        last_res = pipeline.process_frame_with_detections(
            frame_bgr, dets, timestamp=(idx + 1) * 0.25
        )

    assert last_res is not None
    assert last_res.frame_index == 25
    assert last_res.total_people > 30
    assert last_res.overall_risk.severity >= RiskLevel.MODERATE.severity
