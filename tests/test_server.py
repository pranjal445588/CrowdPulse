"""Automated API & static web server tests for Part 4 CrowdPulse Command Center."""

from __future__ import annotations

from pathlib import Path
import sys

from starlette.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from server import app

client = TestClient(app)


def test_server_health_and_static_index() -> None:
    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    health = health_res.json()
    assert health["status"] == "online"
    assert health["zones_count"] == 6
    assert health["cv_accuracy_pct"] >= 75.0

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers.get("content-type", "")
    assert "CrowdPulse" in root_res.text


def test_server_dashboard_data_policies() -> None:
    for policy in ("conservative", "rf_primary"):
        res = client.get(f"/api/dashboard-data?policy={policy}")
        assert res.status_code == 200
        body = res.json()
        assert body["policy"] == policy
        assert body["mode"] == "live-backend"
        report = body["report"]
        assert len(report["zones"]) == 6
        assert len(report["zones"][0]["horizons"]) == 4
        assert report["evaluation"]["cv_accuracy_mean"] >= 0.75
        assert 0.0 <= report["overall_stampede_prob_pct"] <= 100.0


def test_server_live_rf_predict_stagnant_crush() -> None:
    payload = {
        "density": 2.55,
        "growth_rate": 0.0,
        "speed": 0.25,
        "flow_score": 0.78,
        "acceleration": -0.5,
        "bottleneck": 0.55,
        "policy": "conservative",
    }
    res = client.post("/api/rf-predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["rf_category"] == "CRITICAL"
    assert data["final_risk"] == "CRITICAL"
    assert abs(sum(data["rf_probabilities"].values()) - 1.0) < 0.02
    assert data["stampede_probability_pct"] >= 65.0


def test_server_live_rf_predict_low_risk() -> None:
    payload = {
        "density": 0.25,
        "growth_rate": -0.2,
        "speed": 1.0,
        "flow_score": 0.12,
        "acceleration": 0.0,
        "bottleneck": 0.04,
        "policy": "conservative",
    }
    res = client.post("/api/rf-predict", json=payload)
    assert res.status_code == 200
    data = res.json()
    assert data["final_risk"] in ("LOW", "MODERATE")
    assert data["stampede_probability_pct"] <= 35.0
