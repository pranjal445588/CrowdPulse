"""Tests for Phase 1 Video & Vision Processing module."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.analytics import Detection
from crowdpulse.vision import HistoricalBottleneckMemory, VideoVisionProcessor


def test_video_vision_processor_six_zones_and_sensors(tmp_path: Path) -> None:
    processor = VideoVisionProcessor()
    width, height = 640, 360

    bg = np.full((height, width, 3), 35, dtype=np.uint8)
    for idx in range(4):
        processor.process_frame(bg, timestamp=idx * 0.5)

    out = None
    for idx in range(4, 10):
        frame = bg.copy()
        shift = (idx - 4) * 3
        for px in range(260, 400, 18):
            for py in range(200, 320, 20):
                cv2.circle(frame, (px + shift, py), 9, (220, 225, 235), -1)
        out = processor.process_frame(
            frame, timestamp=idx * 0.5, update_historical_memory=True
        )

    assert out is not None
    assert len(out.zones) == 6
    z5 = next(z for z in out.zones if z.zone_id == "zone_5")
    assert z5.occupancy_pct > 25.0
    assert z5.bw_mask_crop_rgb.shape == (96, 210, 3)
    assert z5.flow_crop_rgb.shape == (96, 210, 3)
    assert z5.heatmap_crop_rgb.shape == (96, 210, 3)

    mem_path = tmp_path / "cam1_history.npz"
    processor.historical_memory.save(mem_path)
    loaded = HistoricalBottleneckMemory.load(mem_path)
    assert loaded.frames_recorded == 6
    assert float(np.max(loaded.normalized_map())) == 1.0


def test_vision_detection_fusion_and_growth_units() -> None:
    processor = VideoVisionProcessor()
    bg = np.full((360, 640, 3), 35, dtype=np.uint8)

    # 3 detections inside Zone 5 (center around x=320, y=260; Zone 5 area=20.0 m^2)
    dets = [
        Detection(track_id=1, bbox=(300.0, 230.0, 324.0, 280.0), confidence=0.9),
        Detection(track_id=2, bbox=(330.0, 230.0, 354.0, 280.0), confidence=0.9),
        Detection(track_id=3, bbox=(280.0, 240.0, 302.0, 290.0), confidence=0.9),
    ]
    # Warm up background subtractor (2 frames) then verify detection fusion at t=0 and t=6.0s
    for idx in range(2):
        processor.process_frame(bg, timestamp=idx * 0.5, detections=[])

    out1 = processor.process_frame(bg, timestamp=1.0, detections=[])
    z5_t0 = next(z for z in out1.zones if z.zone_id == "zone_5")
    assert z5_t0.people_count == 0
    assert z5_t0.density == 0.0

    # At t=7.0s (6s = 0.1 min later), adding 3 detections raises occupancy and computes %/min cleanly
    out2 = processor.process_frame(bg, timestamp=7.0, detections=dets)
    z5_t6 = next(z for z in out2.zones if z.zone_id == "zone_5")
    assert out2.total_people == 3
    assert z5_t6.people_count == 3
    assert z5_t6.density == pytest.approx(3 / 20.0, abs=1e-3)
    assert z5_t6.occupancy_pct > z5_t0.occupancy_pct
    assert z5_t6.growth_pct_per_min > 0.0
