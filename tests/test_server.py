"""Automated API & static web server tests for Part 4 CrowdPulse Command Center."""

from __future__ import annotations

import base64
from pathlib import Path
import sys

import cv2
import numpy as np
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


def test_server_live_webcam_frame_and_reset() -> None:
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    cv2.rectangle(frame, (260, 120), (340, 280), (190, 200, 210), -1)
    ok, buf = cv2.imencode(".jpg", frame)
    assert ok
    img_b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")

    for feed in ("cctv", "heatmap", "mask", "flow"):
        res = client.post(
            "/api/live-frame",
            json={"image_b64": img_b64, "feed": feed, "mirror": True},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["image_b64"].startswith("data:image/jpeg;base64,")
        assert len(body["report"]["zones"]) == 6

    rst = client.post("/api/live-reset")
    assert rst.status_code == 200
    assert rst.json()["status"] == "reset"


def test_server_private_network_access_header() -> None:
    res = client.options(
        "/api/health",
        headers={
            "Origin": "https://pranjal445588.github.io",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Private-Network": "true",
        },
    )
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-private-network") == "true"
