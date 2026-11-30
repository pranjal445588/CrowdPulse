"""Tests for Phase 1 Video & Vision Processing module."""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.vision import HistoricalBottleneckMemory, VideoVisionProcessor


def test_video_vision_processor_six_zones_and_sensors(tmp_path: Path) -> None:
    processor = VideoVisionProcessor()
    width, height = 640, 360

    # Feed static background frames first so MOG2 learns empty concourse
    bg = np.full((height, width, 3), 35, dtype=np.uint8)
    for idx in range(4):
        processor.process_frame(bg, timestamp=idx * 0.5)

    # Introduce dense moving crowd blobs inside Zone 5 (center-bottom Gate)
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

    # Verify historical bottleneck persistence
    mem_path = tmp_path / "cam1_history.npz"
    processor.historical_memory.save(mem_path)
    loaded = HistoricalBottleneckMemory.load(mem_path)
    assert loaded.frames_recorded == 6
    assert float(np.max(loaded.normalized_map())) == 1.0
