"""Automated unit and end-to-end tests for standalone Part 2 SurgeSense AI."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.analytics import Detection
from crowdpulse.config import RiskLevel
from crowdpulse.detector import BaseDetector
from crowdpulse.surgesense import (
    SurgeSenseAI,
    _YoloPredictTracker,
    _is_plausible_human_box,
    _nms_xyxy,
    degrees_to_heading,
    estimate_time_to_critical,
    generate_guard_directive,
)


class _MockCrowdDetector(BaseDetector):
    """Deterministic mock detector simulating moving pedestrians across zones."""

    def __init__(self) -> None:
        self.step = 0

    def reset(self) -> None:
        self.step = 0

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[Detection]:
        self.step += 1
        shift = self.step * 6.0
        dets: list[Detection] = []
        # Cluster 10 people in Zone 5 (Center Staircase: x=0.31..0.68, y=0.49..0.99 -> x~260..370, y~220..260)
        for i in range(10):
            x = 265.0 + (i % 5) * 22.0 + (shift % 12.0)
            y = 222.0 + (i // 5) * 32.0
            dets.append(Detection(track_id=i + 1, bbox=(x - 10, y - 20, x + 10, y + 20)))
        # 4 people in Zone 1 (Upper-Left Hall: x=0.02..0.33, y=0.10..0.49 -> x~40..170, y~80..130)
        for j in range(4):
            x = 40.0 + j * 25.0 + (shift % 15.0)
            y = 85.0 + j * 8.0
            dets.append(Detection(track_id=100 + j, bbox=(x - 10, y - 20, x + 10, y + 20)))
        return dets


def test_surgesense_helpers_and_nms() -> None:
    assert degrees_to_heading(0.0, 1.0) == "E"
    assert degrees_to_heading(90.0, 1.0) == "S"
    assert degrees_to_heading(-90.0, 1.0) == "N"
    assert degrees_to_heading(180.0, 1.0) == "W"
    assert degrees_to_heading(45.0, 0.05) == "Stationary"

    assert estimate_time_to_critical(85.0, 2.0) == 0.0
    assert estimate_time_to_critical(60.0, 10.0) == 2.0
    assert estimate_time_to_critical(50.0, 0.0) is None

    msg = generate_guard_directive("Zone 5 (Gate)", RiskLevel.CRITICAL, 24, 88.0, True, "Zone 3")
    assert "Deploy 4 guards" in msg
    assert "Zone 3" in msg

    # Verify cross-tile NMS deduplicates overlapping boxes while preserving distinct people
    kept = _nms_xyxy(
        [(10, 10, 50, 90), (12, 12, 52, 91), (200, 100, 240, 180)],
        [0.85, 0.70, 0.90],
        iou_thr=0.50,
    )
    assert kept == [2, 0]


def test_surgesense_end_to_end_extract_train_predict(tmp_path: Path) -> None:
    vid_path = tmp_path / "sample_cctv.mp4"
    writer = cv2.VideoWriter(
        str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (640, 360)
    )
    for f in range(18):
        frame = np.full((360, 640, 3), 38, dtype=np.uint8)
        for i in range(10):
            cx = int(265 + (i % 5) * 22 + (f * 3) % 15)
            cy = int(222 + (i // 5) * 32)
            cv2.circle(frame, (cx, cy), 11, (220, 225, 235), -1)
        writer.write(frame)
    writer.release()

    engine = SurgeSenseAI(detector=_MockCrowdDetector(), decision_policy="conservative")
    csv_path = tmp_path / "features.csv"
    npz_path = tmp_path / "memory.npz"
    model_path = tmp_path / "rf.joblib"
    metrics_path = tmp_path / "metrics.json"
    report_path = tmp_path / "report.json"
    snap_path = tmp_path / "snapshot.png"

    df = engine.extract_features_from_video(
        vid_path,
        max_frames=12,
        frame_stride=1,
        save_csv_path=csv_path,
        save_memory_path=npz_path,
    )
    assert csv_path.exists()
    assert npz_path.exists()
    assert len(df) == 12 * 6

    metrics = engine.train_on_video_features(
        df, model_path=model_path, metrics_path=metrics_path
    )
    assert model_path.exists()
    assert metrics_path.exists()
    assert metrics["real_video_samples"] == 72
    assert metrics["accuracy"] >= 0.80

    reports = engine.predict_video(
        vid_path,
        max_frames=8,
        frame_stride=1,
        model_path=model_path,
        save_report_path=report_path,
        save_snapshot_path=snap_path,
    )
    assert report_path.exists()
    assert snap_path.exists() and snap_path.stat().st_size > 1000
    assert len(reports) == 8
    latest = reports[-1]
    assert latest.total_people == 14
    assert len(latest.zones) == 6
    z5 = next(z for z in latest.zones if z.zone_id == "zone_5")
    assert z5.people_count == 10
    assert z5.final_risk in ("LOW", "MODERATE", "HIGH", "CRITICAL")
    for z in latest.zones:
        assert f"toward {z.zone_name}" not in z.guard_directive
        assert f"via {z.zone_name}" not in z.guard_directive


def test_surgesense_refined_nms_geometry_and_coasting() -> None:
    # Reject skinny vertical pillars (ar > 4.6) & flat horizontal rails, keep 10x22 distant humans
    assert _is_plausible_human_box((100, 100, 110, 122), 1920, 1080) is True
    assert _is_plausible_human_box((50, 50, 62, 190), 1920, 1080) is False  # ar=11.7 pillar
    assert _is_plausible_human_box((50, 50, 140, 75), 1920, 1080) is False  # ar=0.28 flat rail
    assert _is_plausible_human_box((50, 1020, 120, 1075), 1920, 1080) is True  # bottom fg shoulder

    # Suppress nested torso-in-body duplicate (IoMin > 0.78) while keeping side-by-side neighbors
    kept = _nms_xyxy(
        [(100, 100, 180, 300), (112, 120, 168, 220), (195, 105, 265, 295)],
        [0.92, 0.74, 0.88],
        iou_thr=0.45,
        ioa_thr=0.78,
    )
    assert kept == [0, 2]

    # Verify EMA smoothing + 1-frame occlusion coasting for confirmed track IDs
    tracker = _YoloPredictTracker(tiled=False, ema_alpha=0.50, max_missed=2)
    tracker._model = object()
    seq = [
        ([(100.0, 100.0, 140.0, 200.0)], [0.90]),
        ([(104.0, 100.0, 144.0, 200.0)], [0.90]),
        ([], []),  # brief occlusion frame -> confirmed track (hits>=2) coasts once
    ]
    step = {"i": 0}

    def _stub_predict(_img, imgsz=640, ox=0, oy=0, conf_override=None):
        out = seq[step["i"]]
        step["i"] += 1
        return out

    tracker._predict_single = _stub_predict  # type: ignore[method-assign]
    blank = np.zeros((360, 640, 3), dtype=np.uint8)

    d1 = tracker.detect_and_track(blank)
    assert len(d1) == 1 and d1[0].track_id == 1

    d2 = tracker.detect_and_track(blank)
    assert len(d2) == 1 and d2[0].track_id == 1
    assert 101.0 < d2[0].bbox[0] < 103.5  # EMA smoothed midpoint (102.0)

    d3 = tracker.detect_and_track(blank)
    assert len(d3) == 1 and d3[0].track_id == 1  # Coasted through 1-frame occlusion!
