"""Part 2 — Standalone SurgeSense AI Engine.

Processes raw CCTV footage with global + 2x2 tiled YOLOv8s human detection and
IoU/centroid tracking, maps people via lower-torso floor anchors onto architectural
perspective zones, trains a Random Forest classifier on extracted video observations,
and renders annotated zone-wise predictions, headings, TTC, and guard directives.
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import subprocess

import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

from crowdpulse.analytics import Detection, ZoneMetrics
from crowdpulse.config import DATA_DIR, MODELS_DIR, RiskLevel
from crowdpulse.crowd_rise import CrowdRiseEngine
from crowdpulse.detector import BaseDetector
from crowdpulse.rf_model import (
    FEATURE_COLUMNS,
    RISK_LABELS,
    combine_risk_decisions,
    generate_training_dataset,
)
from crowdpulse.vision import (
    PolygonZone,
    VideoVisionProcessor,
    ZoneVisionData,
)

SURGESENSE_FEATURES_CSV = DATA_DIR / "surgesense_video_features.csv"
SURGESENSE_MEMORY_NPZ = MODELS_DIR / "surgesense_bottleneck_map.npz"
SURGESENSE_MODEL_PATH = MODELS_DIR / "surgesense_rf.joblib"
SURGESENSE_METRICS_PATH = MODELS_DIR / "surgesense_metrics.json"
SURGESENSE_REPORT_PATH = DATA_DIR / "surgesense_predictions.json"

# Architectural perspective 6-zone layout calibrated for concourse hall + foreground staircases
SURGESENSE_ZONES: tuple[PolygonZone, ...] = (
    PolygonZone(
        "zone_1",
        "Zone 1",
        "Upper-Left Hall",
        ((0.02, 0.06), (0.33, 0.06), (0.31, 0.49), (0.00, 0.49)),
        area_m2=34.0,
    ),
    PolygonZone(
        "zone_2",
        "Zone 2",
        "Upper-Center Hall",
        ((0.33, 0.06), (0.67, 0.06), (0.68, 0.49), (0.31, 0.49)),
        area_m2=34.0,
    ),
    PolygonZone(
        "zone_3",
        "Zone 3",
        "Upper-Right Doors",
        ((0.67, 0.06), (0.98, 0.06), (1.00, 0.49), (0.68, 0.49)),
        area_m2=34.0,
    ),
    PolygonZone(
        "zone_4",
        "Zone 4",
        "Left Staircase",
        ((0.00, 0.49), (0.31, 0.49), (0.36, 0.99), (0.00, 0.99)),
        area_m2=11.0,
    ),
    PolygonZone(
        "zone_5",
        "Zone 5",
        "Center Staircase",
        ((0.31, 0.49), (0.68, 0.49), (0.65, 0.99), (0.36, 0.99)),
        area_m2=11.0,
    ),
    PolygonZone(
        "zone_6",
        "Zone 6",
        "Right Exit Lane",
        ((0.68, 0.49), (1.00, 0.49), (1.00, 0.99), (0.65, 0.99)),
        area_m2=11.0,
    ),
)

_HEADINGS = ("E", "SE", "S", "SW", "W", "NW", "N", "NE")


def _floor_anchor(det: Detection) -> tuple[float, float]:
    """Ground-projected lower-torso anchor (72% down bbox) for perspective zone assignment."""
    x1, y1, x2, y2 = det.bbox
    return ((x1 + x2) / 2.0, y1 + 0.72 * (y2 - y1))


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _is_plausible_human_box(
    box: tuple[float, float, float, float], frame_w: int, frame_h: int
) -> bool:
    """Filter out skinny vertical pillars, flat railing boxes, and oversized artifacts."""
    bw = box[2] - box[0]
    bh = box[3] - box[1]
    if bw < 9.0 or bh < 14.0 or bw > 0.42 * frame_w or bh > 0.72 * frame_h:
        return False
    ar = bh / max(bw, 1e-5)
    min_ar = 0.55 if box[3] >= 0.95 * frame_h else 0.80
    return min_ar <= ar <= 4.6


def _nms_xyxy(
    boxes: list[tuple[float, float, float, float]],
    scores: list[float],
    iou_thr: float = 0.45,
    ioa_thr: float = 0.78,
) -> list[int]:
    """Containment-aware NumPy NMS deduplicating overlaps and nested torso-in-body boxes."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=np.float32)
    s = np.array(scores, dtype=np.float32)
    x1, y1, x2, y2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    widths = np.maximum(0.0, x2 - x1)
    heights = np.maximum(0.0, y2 - y1)
    cx = 0.5 * (x1 + x2)
    areas = widths * heights
    order = s.argsort()[::-1]
    keep: list[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-6)
        min_area = np.minimum(areas[i], areas[rest])
        max_area = np.maximum(areas[i], areas[rest])
        iomin = inter / (min_area + 1e-6)
        aligned = np.abs(cx[i] - cx[rest]) < 0.35 * np.maximum(widths[i], widths[rest])
        nested_dup = (iomin > ioa_thr) & aligned & ((min_area / (max_area + 1e-6)) > 0.18)
        order = rest[(iou <= iou_thr) & (~nested_dup)]
    return keep


@dataclass
class _TrackEntry:
    bbox: tuple[float, float, float, float]
    vx: float = 0.0
    vy: float = 0.0
    conf: float = 1.0
    hits: int = 1
    missed: int = 0


class _YoloPredictTracker(BaseDetector):
    """High-recall SAHI-style global + batched 3x2 tiled YOLOv8s predictor with EMA tracker."""

    def __init__(
        self,
        model_name: str = "yolov8s.pt",
        conf: float = 0.18,
        tile_conf: float = 0.14,
        imgsz: int = 1280,
        tiled: bool = True,
        tile_grid: tuple[int, int] = (3, 2),
        tile_overlap: float = 0.22,
        tile_imgsz: int = 832,
        nms_iou: float = 0.45,
        ioa_thr: float = 0.78,
        ema_alpha: float = 0.68,
        max_det: int = 300,
        max_match_dist: float = 95.0,
        max_missed: int = 2,
    ) -> None:
        self.model_name = model_name
        self.conf = conf
        self.tile_conf = tile_conf
        self.imgsz = imgsz
        self.tiled = tiled
        self.tile_grid = tile_grid
        self.tile_overlap = tile_overlap
        self.tile_imgsz = tile_imgsz
        self.nms_iou = nms_iou
        self.ioa_thr = ioa_thr
        self.ema_alpha = ema_alpha
        self.max_det = max_det
        self.max_match_dist = max_match_dist
        self.max_missed = max_missed
        self._model = None
        self._next_id = 1
        self._active_tracks: dict[int, _TrackEntry] = {}

    def _ensure_model(self) -> None:
        if self._model is None:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)

    def reset(self) -> None:
        self._active_tracks.clear()
        self._next_id = 1

    @staticmethod
    def _extract_result_boxes(
        res_item, ox: int = 0, oy: int = 0
    ) -> tuple[list[tuple[float, float, float, float]], list[float]]:
        boxes_out: list[tuple[float, float, float, float]] = []
        scores_out: list[float] = []
        if res_item is not None and res_item.boxes is not None:
            xyxy = res_item.boxes.xyxy.cpu().numpy()
            confs = (
                res_item.boxes.conf.cpu().numpy()
                if res_item.boxes.conf is not None
                else np.ones(len(xyxy))
            )
            for b, c in zip(xyxy, confs):
                boxes_out.append(
                    (float(b[0] + ox), float(b[1] + oy), float(b[2] + ox), float(b[3] + oy))
                )
                scores_out.append(float(c))
        return boxes_out, scores_out

    def _predict_single(
        self,
        img_bgr: np.ndarray,
        imgsz: int,
        ox: int = 0,
        oy: int = 0,
        conf_override: float | None = None,
    ) -> tuple[list[tuple[float, float, float, float]], list[float]]:
        res = self._model.predict(
            img_bgr,
            classes=[0],
            conf=self.conf if conf_override is None else conf_override,
            imgsz=imgsz,
            max_det=self.max_det,
            verbose=False,
        )
        return self._extract_result_boxes(res[0] if res else None, ox=ox, oy=oy)

    def _collect_tiled_candidates(
        self, frame_bgr: np.ndarray, w: int, h: int
    ) -> tuple[list[tuple[float, float, float, float]], list[float]]:
        nx, ny = max(self.tile_grid[0], 1), max(self.tile_grid[1], 1)
        ov = self.tile_overlap
        tw = min(w, int(round((w / float(nx)) * (1.0 + ov))))
        th = min(h, int(round((h / float(ny)) * (1.0 + ov))))
        xs = [0] if nx == 1 else [int(round(i * (w - tw) / (nx - 1))) for i in range(nx)]
        ys = [0] if ny == 1 else [int(round(j * (h - th) / (ny - 1))) for j in range(ny)]
        coords = [(x0, y0) for y0 in ys for x0 in xs]
        tiles = [frame_bgr[y0 : y0 + th, x0 : x0 + tw] for x0, y0 in coords]

        boxes_out: list[tuple[float, float, float, float]] = []
        scores_out: list[float] = []

        if self._model is not None:
            results = self._model.predict(
                tiles,
                classes=[0],
                conf=self.tile_conf,
                imgsz=self.tile_imgsz,
                max_det=self.max_det,
                verbose=False,
            )
            raw_tile_preds = [
                self._extract_result_boxes(r, ox=0, oy=0) for r in results
            ]
        else:
            raw_tile_preds = [
                self._predict_single(tile, imgsz=self.tile_imgsz, ox=0, oy=0)
                for tile in tiles
            ]

        for (x0, y0), (tb, ts) in zip(coords, raw_tile_preds):
            for (bx1, by1, bx2, by2), sc in zip(tb, ts):
                # Reject partial silhouettes sliced along an interior tile boundary
                clipped_interior = (
                    (x0 > 0 and bx1 < 6.0)
                    or (x0 + tw < w and bx2 > tw - 6.0)
                    or (y0 > 0 and by1 < 6.0)
                    or (y0 + th < h and by2 > th - 6.0)
                )
                if clipped_interior:
                    continue
                boxes_out.append((bx1 + x0, by1 + y0, bx2 + x0, by2 + y0))
                scores_out.append(sc)
        return boxes_out, scores_out

    def detect_and_track(self, frame_bgr: np.ndarray) -> list[Detection]:
        self._ensure_model()
        h, w = frame_bgr.shape[:2]

        all_boxes, all_scores = self._predict_single(frame_bgr, imgsz=self.imgsz)

        # Overlapping batched 3x2 tiles boost recall on distant upper concourse & crowded stairs
        if self.tiled and w >= 900:
            tb, ts = self._collect_tiled_candidates(frame_bgr, w, h)
            all_boxes.extend(tb)
            all_scores.extend(ts)

        filtered_boxes: list[tuple[float, float, float, float]] = []
        filtered_scores: list[float] = []
        for box, sc in zip(all_boxes, all_scores):
            if _is_plausible_human_box(box, w, h):
                filtered_boxes.append(box)
                filtered_scores.append(sc)

        kept_idx = _nms_xyxy(
            filtered_boxes,
            filtered_scores,
            iou_thr=self.nms_iou,
            ioa_thr=self.ioa_thr,
        )
        detections_raw = [(filtered_boxes[i], filtered_scores[i]) for i in kept_idx]

        # Global best-pair assignment using constant-velocity prediction + IoU/distance affinity
        candidate_pairs: list[tuple[float, int, int]] = []
        for d_idx, (bbox, _) in enumerate(detections_raw):
            bw = bbox[2] - bbox[0]
            bh = bbox[3] - bbox[1]
            cx = 0.5 * (bbox[0] + bbox[2])
            cy = 0.5 * (bbox[1] + bbox[3])
            for tid, tr in self._active_tracks.items():
                tbw = tr.bbox[2] - tr.bbox[0]
                tbh = tr.bbox[3] - tr.bbox[1]
                pred_box = (
                    tr.bbox[0] + tr.vx,
                    tr.bbox[1] + tr.vy,
                    tr.bbox[2] + tr.vx,
                    tr.bbox[3] + tr.vy,
                )
                px = 0.5 * (pred_box[0] + pred_box[2])
                py = 0.5 * (pred_box[1] + pred_box[3])
                dist = math.hypot(cx - px, cy - py)
                iou = _bbox_iou(bbox, pred_box)
                gate = min(
                    self.max_match_dist,
                    max(28.0, 1.35 * max(bw, bh, tbw, tbh)),
                )
                if dist <= gate or iou > 0.12:
                    affinity = (
                        iou * 2.2
                        + (1.0 - min(dist / max(gate, 1.0), 1.0))
                        + (0.15 if tr.hits >= 2 else 0.0)
                    )
                    candidate_pairs.append((affinity, tid, d_idx))

        candidate_pairs.sort(key=lambda item: item[0], reverse=True)
        matched_tids: set[int] = set()
        matched_d_idxs: set[int] = set()
        matches: dict[int, int] = {}
        for _, tid, d_idx in candidate_pairs:
            if tid in matched_tids or d_idx in matched_d_idxs:
                continue
            matched_tids.add(tid)
            matched_d_idxs.add(d_idx)
            matches[d_idx] = tid

        assigned: list[Detection] = []
        new_tracks: dict[int, _TrackEntry] = {}
        alpha = self.ema_alpha

        for d_idx, (bbox, conf) in enumerate(detections_raw):
            tid = matches.get(d_idx)
            if tid is not None:
                prev = self._active_tracks[tid]
                old_cx = 0.5 * (prev.bbox[0] + prev.bbox[2])
                old_cy = 0.5 * (prev.bbox[1] + prev.bbox[3])
                new_cx = 0.5 * (bbox[0] + bbox[2])
                new_cy = 0.5 * (bbox[1] + bbox[3])
                nvx = 0.55 * (new_cx - old_cx) + 0.45 * prev.vx
                nvy = 0.55 * (new_cy - old_cy) + 0.45 * prev.vy
                smooth_box = (
                    alpha * bbox[0] + (1.0 - alpha) * prev.bbox[0],
                    alpha * bbox[1] + (1.0 - alpha) * prev.bbox[1],
                    alpha * bbox[2] + (1.0 - alpha) * prev.bbox[2],
                    alpha * bbox[3] + (1.0 - alpha) * prev.bbox[3],
                )
                new_tracks[tid] = _TrackEntry(
                    bbox=smooth_box,
                    vx=nvx,
                    vy=nvy,
                    conf=conf,
                    hits=prev.hits + 1,
                    missed=0,
                )
                assigned.append(Detection(track_id=tid, bbox=smooth_box, confidence=conf))
            else:
                new_id = self._next_id
                self._next_id += 1
                new_tracks[new_id] = _TrackEntry(bbox=bbox, conf=conf, hits=1, missed=0)
                assigned.append(Detection(track_id=new_id, bbox=bbox, confidence=conf))

        # 1-frame occlusion coasting for confirmed tracks prevents flicker in dense crushes
        for tid, tr in self._active_tracks.items():
            if tid in matched_tids:
                continue
            missed_next = tr.missed + 1
            if missed_next <= self.max_missed:
                coast_box = (
                    max(0.0, min(float(w - 2), tr.bbox[0] + tr.vx)),
                    max(0.0, min(float(h - 2), tr.bbox[1] + tr.vy)),
                    max(2.0, min(float(w), tr.bbox[2] + tr.vx)),
                    max(2.0, min(float(h), tr.bbox[3] + tr.vy)),
                )
                new_tracks[tid] = _TrackEntry(
                    bbox=coast_box,
                    vx=tr.vx * 0.7,
                    vy=tr.vy * 0.7,
                    conf=tr.conf,
                    hits=tr.hits,
                    missed=missed_next,
                )
                if missed_next == 1 and tr.hits >= 2:
                    assigned.append(
                        Detection(
                            track_id=tid,
                            bbox=coast_box,
                            confidence=tr.conf * 0.82,
                        )
                    )

        self._active_tracks = new_tracks
        return assigned


@dataclass
class SurgeSenseZonePrediction:
    """Complete SurgeSense AI prediction and telemetry for one zone."""

    zone_id: str
    zone_name: str
    subtitle: str
    people_count: int
    density: float
    occupancy_pct: float
    growth_rate_per_sec: float
    growth_pct_per_min: float
    avg_speed_mps: float
    flow_speed_px: float
    direction_deg: float
    movement_heading: str
    acceleration: float
    flow_disorder: float
    bottleneck_indicator: float
    bottleneck_detected: bool
    historical_match_pct: float
    crowd_rise_score: float
    crowd_rise_category: str
    crowd_rise_subscores: dict[str, float]
    rf_category: str
    rf_probabilities: dict[str, float]
    final_risk: str
    estimated_time_to_critical_min: float | None
    guard_directive: str


@dataclass
class SurgeSenseFrameReport:
    """Complete frame-level SurgeSense AI assessment across all zones."""

    frame_index: int
    timestamp: float
    total_people: int
    overall_risk_score: float
    overall_risk: str
    estimated_time_to_critical_min: float | None
    bottleneck_zones: int
    zones: list[SurgeSenseZonePrediction]
    alerts: list[str]


def degrees_to_heading(angle_deg: float, speed: float, min_speed: float = 0.15) -> str:
    """Convert image-plane atan2 angle in degrees to an 8-point compass heading."""
    if speed < min_speed:
        return "Stationary"
    norm_deg = (angle_deg + 360.0) % 360.0
    idx = int((norm_deg + 22.5) // 45.0) % 8
    return _HEADINGS[idx]


def estimate_time_to_critical(
    current_score: float,
    score_rate_per_min: float,
    critical_threshold: float = 80.0,
) -> float | None:
    """Estimate minutes remaining until CROWD-RISE risk crosses the critical threshold."""
    if current_score >= critical_threshold:
        return 0.0
    if score_rate_per_min <= 0.5:
        return None
    minutes = (critical_threshold - current_score) / score_rate_per_min
    return round(min(minutes, 60.0), 1)


def generate_guard_directive(
    zone_name: str,
    final_risk: RiskLevel,
    people_count: int,
    occupancy_pct: float,
    bottleneck: bool,
    safest_zone_name: str,
) -> str:
    """Generate an actionable guard deployment directive for a zone's risk state."""
    if final_risk == RiskLevel.CRITICAL:
        action = "halt upstream inflow and open bypass" if bottleneck else "clear exit lanes"
        return (
            f"Deploy 4 guards to {zone_name} immediately ({people_count} pax, "
            f"{occupancy_pct:.0f}% occ) — {action} toward {safest_zone_name}."
        )
    if final_risk == RiskLevel.HIGH:
        return (
            f"Deploy 2–3 guards to {zone_name} ({people_count} pax, {occupancy_pct:.0f}% occ) "
            f"to meter inflow and redirect overflow via {safest_zone_name}."
        )
    if final_risk == RiskLevel.MODERATE:
        return (
            f"Position 1 standby guard near {zone_name} ({people_count} pax); "
            "monitor speed for stall formation."
        )
    return f"Routine patrol in {zone_name} ({people_count} pax) — flow unobstructed."


def _label_physical_regime(
    density: float,
    occupancy_pct: float,
    growth_rate: float,
    speed: float,
    flow_score: float,
    bottleneck: float,
) -> str:
    """Assign independent physical crowd-risk regime labels for realistic multi-zone contrast."""
    if (
        (density >= 1.80 and bottleneck >= 0.50)
        or density >= 2.00
        or (density >= 1.45 and flow_score >= 0.70 and growth_rate >= 1.0)
    ):
        return RiskLevel.CRITICAL.value
    if (
        density >= 1.20
        or (density >= 0.90 and bottleneck >= 0.42)
        or (speed >= 1.75 and flow_score >= 0.55)
    ):
        return RiskLevel.HIGH.value
    if density >= 0.55 or growth_rate >= 0.45 or (density >= 0.35 and flow_score >= 0.35):
        return RiskLevel.MODERATE.value
    return RiskLevel.LOW.value


class _H264VideoWriter:
    """Encodes BGR frames into universally playable H.264 (avc1/yuv420p) MP4 via ffmpeg."""

    def __init__(self, output_path: Path, width: int, height: int, fps: float) -> None:
        self.output_path = output_path
        # yuv420p requires even width and height
        self.width = width - (width % 2)
        self.height = height - (height % 2)
        self._proc: subprocess.Popen[bytes] | None = None
        self._cv_writer: cv2.VideoWriter | None = None

        try:
            import imageio_ffmpeg

            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            cmd = [
                ffmpeg_exe,
                "-y",
                "-f",
                "rawvideo",
                "-vcodec",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{self.width}x{self.height}",
                "-r",
                f"{fps:.2f}",
                "-i",
                "-",
                "-an",
                "-vcodec",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except ImportError:
            self._cv_writer = cv2.VideoWriter(
                str(output_path),
                cv2.VideoWriter_fourcc(*"mp4v"),
                fps,
                (self.width, self.height),
            )

    def write(self, frame_bgr: np.ndarray) -> None:
        cropped = frame_bgr[: self.height, : self.width]
        if self._proc is not None and self._proc.stdin is not None:
            self._proc.stdin.write(np.ascontiguousarray(cropped).tobytes())
        elif self._cv_writer is not None:
            self._cv_writer.write(cropped)

    def release(self) -> None:
        if self._proc is not None:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
            _, err = self._proc.communicate()
            if self._proc.returncode != 0:
                msg = err.decode("utf-8", errors="ignore") if err else "unknown ffmpeg error"
                raise RuntimeError(f"H.264 ffmpeg encoding failed: {msg}")
            self._proc = None
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None


def _scale_detections(
    detections: list[Detection], src_w: int, src_h: int, dst_w: int, dst_h: int
) -> list[Detection]:
    """Scale bounding boxes cleanly from native frame coordinates to target coords."""
    if src_w == dst_w and src_h == dst_h:
        return detections
    sx = dst_w / max(src_w, 1)
    sy = dst_h / max(src_h, 1)
    return [
        Detection(
            track_id=d.track_id,
            bbox=(d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy),
            confidence=d.confidence,
        )
        for d in detections
    ]


def draw_corner_box(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    box_color: tuple[int, int, int] = (195, 220, 90),
    corner_color: tuple[int, int, int] = (55, 215, 255),
) -> None:
    """Draw a clean thin bounding box with bright tactical corner L-brackets."""
    cv2.rectangle(canvas, (x1, y1), (x2, y2), box_color, 1)
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    clen = max(3, min(9, int(min(bw, bh) * 0.24)))
    for px, py, sx, sy in (
        (x1, y1, 1, 1),
        (x2, y1, -1, 1),
        (x1, y2, 1, -1),
        (x2, y2, -1, -1),
    ):
        cv2.line(canvas, (px, py), (px + sx * clen, py), corner_color, 2)
        cv2.line(canvas, (px, py), (px, py + sy * clen), corner_color, 2)


class SurgeSenseAI:
    """Standalone SurgeSense AI engine: Tiled YOLOv8s + Video RF Training + Zone Prediction."""

    def __init__(
        self,
        model_name: str = "yolov8s.pt",
        yolo_conf: float = 0.18,
        yolo_imgsz: int = 1280,
        tiled: bool = True,
        zones: tuple[PolygonZone, ...] = SURGESENSE_ZONES,
        px_per_meter: float = 60.0,
        decision_policy: str = "conservative",
        detector: BaseDetector | None = None,
    ) -> None:
        self.zones = zones
        self.px_per_meter = max(px_per_meter, 1.0)
        self.decision_policy = decision_policy
        self.model_name = model_name
        self.yolo_imgsz = yolo_imgsz
        self.tiled = tiled
        self.detector: BaseDetector = detector or _YoloPredictTracker(
            model_name=model_name, conf=yolo_conf, imgsz=yolo_imgsz, tiled=tiled
        )
        self.crowd_rise = CrowdRiseEngine()
        self.vision_proc = VideoVisionProcessor(zones=zones)
        self.rf_model: RandomForestClassifier | None = None

        self._track_prev: dict[int, tuple[float, float, float, float]] = {}
        self._track_vel: dict[int, tuple[float, float]] = {}
        self._zone_prev_count: dict[str, deque[tuple[int, float]]] = {}
        self._zone_prev_speed: dict[str, tuple[float, float]] = {}
        self._zone_score_hist: dict[str, deque[tuple[float, float]]] = {}

    def _reset_kinematics(self) -> None:
        self.detector.reset()
        self.vision_proc.reset()
        self._track_prev.clear()
        self._track_vel.clear()
        self._zone_prev_count.clear()
        self._zone_prev_speed.clear()
        self._zone_score_hist.clear()

    def _compute_native_kinematics(
        self, detections: list[Detection], timestamp: float
    ) -> dict[int, tuple[float, float, float, float]]:
        """Return {track_id: (vx_mps, vy_mps, speed_mps, accel_mps2)} with EMA smoothing."""
        kin: dict[int, tuple[float, float, float, float]] = {}
        for det in detections:
            xc, yc = _floor_anchor(det)
            prev = self._track_prev.get(det.track_id)
            if prev is not None and timestamp > prev[3]:
                dt = timestamp - prev[3]
                dx_px = xc - prev[0]
                dy_px = yc - prev[1]
                vx = (dx_px / self.px_per_meter) / dt
                vy = (dy_px / self.px_per_meter) / dt
                raw_spd = math.hypot(vx, vy)
                spd = min(raw_spd, 3.2)
                if raw_spd > 3.2 and raw_spd > 1e-6:
                    scale_s = 3.2 / raw_spd
                    vx *= scale_s
                    vy *= scale_s
                acc = (spd - prev[2]) / dt
                old_vx, old_vy = self._track_vel.get(det.track_id, (dx_px, dy_px))
                self._track_vel[det.track_id] = (
                    0.55 * dx_px + 0.45 * old_vx,
                    0.55 * dy_px + 0.45 * old_vy,
                )
            else:
                vx, vy, spd, acc = 0.0, 0.0, 0.0, 0.0
                self._track_vel[det.track_id] = (0.0, 0.0)
            self._track_prev[det.track_id] = (xc, yc, spd, timestamp)
            kin[det.track_id] = (vx, vy, spd, acc)
        return kin

    def _step_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        update_memory: bool = True,
        precomputed_dets: list[Detection] | None = None,
    ) -> tuple[list[tuple[ZoneMetrics, ZoneVisionData, float, float]], list[Detection]]:
        """Run native-res YOLO (or reuse cached dets) + vision + zone kinematics on one frame."""
        raw_h, raw_w = frame_bgr.shape[:2]
        native_dets = (
            self.detector.detect_and_track(frame_bgr)
            if precomputed_dets is None
            else precomputed_dets
        )
        kin_map = self._compute_native_kinematics(native_dets, timestamp)

        proc_frame = self.vision_proc.resize_frame(frame_bgr, max_proc_width=768)
        proc_h, proc_w = proc_frame.shape[:2]
        scaled_dets = _scale_detections(native_dets, raw_w, raw_h, proc_w, proc_h)

        vis_out = self.vision_proc.process_frame(
            proc_frame,
            timestamp=timestamp,
            update_historical_memory=update_memory,
            max_proc_width=768,
            detections=scaled_dets,
            draw_detections=False,
        )

        zone_bundles: list[tuple[ZoneMetrics, ZoneVisionData, float, float]] = []
        for zone, z_vis in zip(self.zones, vis_out.zones):
            poly_native = zone.to_pixel_polygon(raw_w, raw_h)
            z_dets = [
                d
                for d in native_dets
                if cv2.pointPolygonTest(poly_native, _floor_anchor(d), False) >= 0
            ]
            n_people = len(z_dets)
            yolo_density = round(n_people / max(zone.area_m2, 1e-6), 4)

            cnt_q = self._zone_prev_count.setdefault(zone.zone_id, deque(maxlen=8))
            if cnt_q and timestamp > cnt_q[0][1]:
                growth_rps = (n_people - cnt_q[0][0]) / (timestamp - cnt_q[0][1])
            else:
                growth_rps = 0.0
            cnt_q.append((n_people, timestamp))

            if z_dets:
                vxs = np.array([kin_map[d.track_id][0] for d in z_dets], dtype=float)
                vys = np.array([kin_map[d.track_id][1] for d in z_dets], dtype=float)
                spds = np.array([kin_map[d.track_id][2] for d in z_dets], dtype=float)
                avg_speed_mps = float(np.mean(spds))
                avg_dir_deg = math.degrees(math.atan2(float(np.mean(vys)), float(np.mean(vxs))))
                norms = np.hypot(vxs, vys)
                moving = norms > 0.08
                if np.any(moving):
                    coh = math.hypot(
                        float(np.mean(vxs[moving] / norms[moving])),
                        float(np.mean(vys[moving] / norms[moving])),
                    )
                    yolo_disorder = float(np.clip(1.0 - coh, 0.0, 1.0))
                else:
                    yolo_disorder = 0.0
            else:
                avg_speed_mps = float(z_vis.speed_px_per_frame * 0.25)
                avg_dir_deg = 0.0
                yolo_disorder = 0.0

            prev_spd = self._zone_prev_speed.get(zone.zone_id)
            if prev_spd is not None and timestamp > prev_spd[1]:
                accel = (avg_speed_mps - prev_spd[0]) / (timestamp - prev_spd[1])
            else:
                accel = 0.0
            self._zone_prev_speed[zone.zone_id] = (avg_speed_mps, timestamp)

            combined_flow = float(
                np.clip(0.55 * z_vis.flow_disorder + 0.45 * yolo_disorder, 0.0, 1.0)
            )
            # Blend real YOLO density with occlusion-backup floor occupancy
            eff_density = max(yolo_density, (z_vis.occupancy_pct / 100.0) * 0.85)
            eff_speed = avg_speed_mps if z_dets else z_vis.speed_px_per_frame * 0.25
            density_factor = min(eff_density / 2.0, 1.0)
            stall_factor = (
                max(0.0, 1.0 - (eff_speed / 0.65))
                if (n_people > 0 or z_vis.occupancy_pct > 25.0)
                else 0.0
            )
            bottleneck_val = float(
                np.clip(
                    0.55 * density_factor * stall_factor
                    + 0.45 * density_factor * combined_flow,
                    0.0,
                    1.0,
                )
            )

            zm = ZoneMetrics(
                zone_id=zone.zone_id,
                zone_name=f"{zone.name} ({zone.subtitle})",
                people_count=n_people,
                density=round(eff_density, 4),
                growth_rate=round(growth_rps, 4),
                avg_speed=round(eff_speed, 4),
                avg_direction_deg=round(avg_dir_deg, 1),
                flow_score=round(combined_flow, 4),
                acceleration=round(accel, 4),
                bottleneck_indicator=round(bottleneck_val, 4),
            )
            zone_bundles.append((zm, z_vis, avg_speed_mps, avg_dir_deg))

        return zone_bundles, native_dets

    def _render_prediction_frame(
        self,
        frame_bgr: np.ndarray,
        native_dets: list[Detection],
        report: SurgeSenseFrameReport,
        out_width: int = 1160,
    ) -> np.ndarray:
        """Render clean 1160px frame with architectural 6 zones, tiled YOLO boxes, and HUD."""
        raw_h, raw_w = frame_bgr.shape[:2]
        scale = out_width / float(max(raw_w, 1))
        out_h = max(1, int(round(raw_h * scale)))
        canvas = cv2.resize(frame_bgr, (out_width, out_h), interpolation=cv2.INTER_AREA)

        # 1. Translucent perspective zone fills & borders
        zone_tags: list[tuple[tuple[int, int], tuple[int, int, int], str]] = []
        for zone, zp in zip(self.zones, report.zones):
            poly_px = zone.to_pixel_polygon(out_width, out_h)
            bgr = RiskLevel(zp.final_risk).color_bgr
            overlay = canvas.copy()
            cv2.fillPoly(overlay, [poly_px], bgr)
            canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0)
            cv2.polylines(canvas, [poly_px], isClosed=True, color=bgr, thickness=2)

            x0 = int(min(poly_px[:, 0])) + 8
            y0 = int(min(poly_px[:, 1])) + 8
            tag = f"{zp.zone_name} • {zp.subtitle} | N={zp.people_count} | {zp.final_risk} | CR:{zp.crowd_rise_score:.0f}"
            zone_tags.append(((x0, y0), bgr, tag))

        # 2. Crisp YOLOv8s corner-bracket boxes, foot-anchor dots, and foreground IDs/arrows
        scaled_dets = _scale_detections(native_dets, raw_w, raw_h, out_width, out_h)
        for det in scaled_dets:
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
            bh = y2 - y1
            draw_corner_box(canvas, x1, y1, x2, y2)
            ax, ay = _floor_anchor(det)
            cv2.circle(canvas, (int(round(ax)), int(round(ay))), 2, (55, 215, 255), -1)

            if bh >= 68:
                tag_txt = f"#{det.track_id}"
                cv2.rectangle(
                    canvas,
                    (x1, max(y1 - 14, 0)),
                    (x1 + len(tag_txt) * 7 + 4, max(y1, 14)),
                    (12, 18, 30),
                    -1,
                )
                cv2.putText(
                    canvas,
                    tag_txt,
                    (x1 + 2, max(y1 - 3, 11)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.34,
                    (255, 248, 225),
                    1,
                    cv2.LINE_AA,
                )

            dx_n, dy_n = self._track_vel.get(det.track_id, (0.0, 0.0))
            disp = math.hypot(dx_n, dy_n) * scale * 2.0
            if 1.5 <= disp <= 85.0:
                if disp > 28.0:
                    ratio = 28.0 / disp
                    vx_p, vy_p = dx_n * scale * 2.0 * ratio, dy_n * scale * 2.0 * ratio
                else:
                    vx_p, vy_p = dx_n * scale * 2.0, dy_n * scale * 2.0
                cx, cy = int(round(ax)), int(round(ay))
                cv2.arrowedLine(
                    canvas,
                    (cx, cy),
                    (int(round(cx + vx_p)), int(round(cy + vy_p))),
                    (74, 222, 128),
                    1,
                    tipLength=0.35,
                )

        # 3. Zone header pills rendered on top
        for (x0, y0), bgr, tag in zone_tags:
            pw = min(355, out_width - x0 - 6)
            cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + 23), (12, 18, 30), -1)
            cv2.rectangle(canvas, (x0, y0), (x0 + pw, y0 + 23), bgr, 1)
            cv2.putText(
                canvas,
                tag,
                (x0 + 6, y0 + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                bgr,
                1,
                cv2.LINE_AA,
            )

        # 4. Top HUD bar
        ttc_txt = (
            f"{report.estimated_time_to_critical_min:.1f}m"
            if report.estimated_time_to_critical_min is not None
            else "Stable"
        )
        mode_tag = "Tiled 3x2" if self.tiled else f"imgsz={self.yolo_imgsz}"
        hud = (
            f"SurgeSense AI | {self.model_name} ({mode_tag}) | People: {report.total_people} | "
            f"Overall: {report.overall_risk} ({report.overall_risk_score:.1f}/100) | TTC: {ttc_txt}"
        )
        cv2.rectangle(canvas, (0, 0), (out_width, 32), (10, 15, 28), -1)
        hud_color = RiskLevel(report.overall_risk).color_bgr
        cv2.putText(
            canvas,
            hud,
            (12, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            hud_color,
            1,
            cv2.LINE_AA,
        )
        return canvas

    def extract_features_from_video(
        self,
        video_path: Path,
        max_frames: int = 16,
        frame_stride: int = 8,
        save_csv_path: Path | None = SURGESENSE_FEATURES_CSV,
        save_memory_path: Path | None = SURGESENSE_MEMORY_NPZ,
    ) -> pd.DataFrame:
        """Process a CCTV video with YOLOv8 and extract structured zone features for training."""
        self._reset_kinematics()
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        rows: list[dict[str, float | int | str]] = []
        raw_idx = 0
        sampled = 0

        try:
            while cap.isOpened() and sampled < max_frames:
                if sampled > 0:
                    for _ in range(max(0, frame_stride - 1)):
                        if not cap.grab():
                            break
                        raw_idx += 1
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break
                raw_idx += 1
                sampled += 1
                ts = raw_idx / fps

                bundles, _ = self._step_frame(frame_bgr, timestamp=ts, update_memory=True)
                for zm, z_vis, _, _ in bundles:
                    risk_lbl = _label_physical_regime(
                        density=zm.density,
                        occupancy_pct=z_vis.occupancy_pct,
                        growth_rate=zm.growth_rate,
                        speed=zm.avg_speed,
                        flow_score=zm.flow_score,
                        bottleneck=zm.bottleneck_indicator,
                    )
                    rows.append(
                        {
                            "frame": sampled,
                            "timestamp": round(ts, 3),
                            "zone_id": zm.zone_id,
                            "people_count": zm.people_count,
                            "occupancy_pct": z_vis.occupancy_pct,
                            "density": zm.density,
                            "growth_rate": zm.growth_rate,
                            "speed": zm.avg_speed,
                            "flow_score": zm.flow_score,
                            "acceleration": zm.acceleration,
                            "bottleneck": zm.bottleneck_indicator,
                            "risk": risk_lbl,
                        }
                    )
        finally:
            cap.release()

        df = pd.DataFrame(rows)
        if save_csv_path is not None:
            save_csv_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(save_csv_path, index=False)
        if save_memory_path is not None:
            self.vision_proc.historical_memory.save(save_memory_path)
        return df

    def train_on_video_features(
        self,
        video_df: pd.DataFrame,
        model_path: Path = SURGESENSE_MODEL_PATH,
        metrics_path: Path = SURGESENSE_METRICS_PATH,
    ) -> dict:
        """Train SurgeSense Random Forest primarily on extracted video features."""
        if video_df.empty:
            raise ValueError("Extracted video feature dataframe is empty.")

        video_counts = {
            lbl: int((video_df["risk"] == lbl).sum()) for lbl in RISK_LABELS
        }
        train_df = video_df[FEATURE_COLUMNS + ["risk"]].copy()

        missing_tiers = [lbl for lbl, cnt in video_counts.items() if cnt < 6]
        anchor_added = 0
        if missing_tiers:
            ref_df = generate_training_dataset(
                n_samples=600, output_path=DATA_DIR / "_tmp_anchor_unused.csv", seed=99
            )
            (DATA_DIR / "_tmp_anchor_unused.csv").unlink(missing_ok=True)
            anchor_parts = []
            for lbl in missing_tiers:
                sub = ref_df[ref_df["risk"] == lbl][FEATURE_COLUMNS + ["risk"]].head(35)
                anchor_parts.append(sub)
                anchor_added += len(sub)
            if anchor_parts:
                train_df = pd.concat([train_df] + anchor_parts, ignore_index=True)

        X = train_df[FEATURE_COLUMNS]
        y = train_df["risk"]
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        model = RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            random_state=42,
        )
        model.fit(X_train, y_train)
        self.rf_model = model

        y_pred = model.predict(X_test)
        acc = float(accuracy_score(y_test, y_pred))
        report = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        importances = {
            feat: round(float(imp), 4)
            for feat, imp in zip(FEATURE_COLUMNS, model.feature_importances_)
        }

        metrics = {
            "accuracy": round(acc, 4),
            "real_video_samples": int(len(video_df)),
            "avg_yolo_people_per_frame": round(
                float(video_df.groupby("frame")["people_count"].sum().mean()), 1
            ),
            "anchor_samples_added": int(anchor_added),
            "video_class_distribution": video_counts,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "feature_importances": importances,
            "classification_report": report,
        }

        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        return metrics

    def _ensure_rf_model(
        self, model_path: Path = SURGESENSE_MODEL_PATH
    ) -> RandomForestClassifier:
        if self.rf_model is not None:
            return self.rf_model
        if not model_path.exists():
            raise FileNotFoundError(
                f"SurgeSense trained model not found at {model_path}. Run train_on_video_features() first."
            )
        self.rf_model = joblib.load(model_path)
        return self.rf_model

    def predict_video(
        self,
        video_path: Path,
        max_frames: int = 45,
        frame_stride: int = 3,
        detect_every: int = 1,
        model_path: Path = SURGESENSE_MODEL_PATH,
        save_report_path: Path | None = SURGESENSE_REPORT_PATH,
        save_annotated_video_path: Path | None = None,
        save_snapshot_path: Path | None = None,
    ) -> list[SurgeSenseFrameReport]:
        """Run SurgeSense AI inference over a video, rendering H.264 MP4 & PNG output."""
        rf = self._ensure_rf_model(model_path=model_path)
        self._reset_kinematics()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        reports: list[SurgeSenseFrameReport] = []
        writer: _H264VideoWriter | None = None
        best_snapshot: tuple[float, np.ndarray] | None = None
        cached_dets: list[Detection] | None = None
        eff_detect_every = 1 if max_frames <= 12 else max(detect_every, 1)
        raw_idx = 0
        sampled = 0

        try:
            while cap.isOpened() and sampled < max_frames:
                if sampled > 0:
                    for _ in range(max(0, frame_stride - 1)):
                        if not cap.grab():
                            break
                        raw_idx += 1
                ret, frame_bgr = cap.read()
                if not ret or frame_bgr is None:
                    break
                raw_idx += 1
                sampled += 1
                ts = raw_idx / fps

                run_det = (sampled - 1) % eff_detect_every == 0 or cached_dets is None
                bundles, native_dets = self._step_frame(
                    frame_bgr,
                    timestamp=ts,
                    update_memory=True,
                    precomputed_dets=None if run_det else cached_dets,
                )
                if run_det:
                    cached_dets = native_dets

                zone_preds: list[SurgeSenseZonePrediction] = []
                alerts: list[str] = []
                overall_risk = RiskLevel.LOW
                overall_score = 0.0
                min_ttc: float | None = None

                for zm, z_vis, avg_speed_mps, avg_dir_deg in bundles:
                    other_zones = [b for b in bundles if b[0].zone_id != zm.zone_id]
                    safest_other = min(other_zones, key=lambda b: b[1].occupancy_pct)
                    safest_name = f"{safest_other[1].name} ({safest_other[1].subtitle})"

                    cr = self.crowd_rise.score(zm)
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
                    rf_label = str(rf.predict(row_df)[0])
                    rf_probs_arr = rf.predict_proba(row_df)[0]
                    rf_probs = {
                        str(c): round(float(p), 4) for c, p in zip(rf.classes_, rf_probs_arr)
                    }
                    rf_cat = RiskLevel(rf_label)

                    final_cat = combine_risk_decisions(
                        cr.category, rf_cat, policy=self.decision_policy
                    )
                    if final_cat.severity > overall_risk.severity:
                        overall_risk = final_cat
                    if cr.total_score > overall_score:
                        overall_score = cr.total_score

                    sc_q = self._zone_score_hist.setdefault(zm.zone_id, deque(maxlen=10))
                    if sc_q and (ts - sc_q[0][1]) >= 0.8:
                        score_rate = (cr.total_score - sc_q[0][0]) / ((ts - sc_q[0][1]) / 60.0)
                    else:
                        score_rate = 0.0
                    sc_q.append((cr.total_score, ts))

                    ttc = estimate_time_to_critical(cr.total_score, score_rate)
                    if ttc is not None and (min_ttc is None or ttc < min_ttc):
                        min_ttc = ttc

                    directive = generate_guard_directive(
                        zone_name=zm.zone_name,
                        final_risk=final_cat,
                        people_count=zm.people_count,
                        occupancy_pct=z_vis.occupancy_pct,
                        bottleneck=z_vis.bottleneck_detected or zm.bottleneck_indicator >= 0.55,
                        safest_zone_name=safest_name,
                    )
                    if final_cat in (RiskLevel.HIGH, RiskLevel.CRITICAL):
                        alerts.append(directive)

                    heading = degrees_to_heading(avg_dir_deg, avg_speed_mps)
                    zone_preds.append(
                        SurgeSenseZonePrediction(
                            zone_id=zm.zone_id,
                            zone_name=z_vis.name,
                            subtitle=z_vis.subtitle,
                            people_count=zm.people_count,
                            density=round(zm.density, 3),
                            occupancy_pct=z_vis.occupancy_pct,
                            growth_rate_per_sec=round(zm.growth_rate, 3),
                            growth_pct_per_min=z_vis.growth_pct_per_min,
                            avg_speed_mps=round(avg_speed_mps, 3),
                            flow_speed_px=z_vis.speed_px_per_frame,
                            direction_deg=round(avg_dir_deg, 1),
                            movement_heading=heading,
                            acceleration=round(zm.acceleration, 3),
                            flow_disorder=round(zm.flow_score, 3),
                            bottleneck_indicator=round(zm.bottleneck_indicator, 3),
                            bottleneck_detected=z_vis.bottleneck_detected,
                            historical_match_pct=z_vis.historical_match_pct,
                            crowd_rise_score=cr.total_score,
                            crowd_rise_category=cr.category.value,
                            crowd_rise_subscores={
                                "O_s": cr.occupancy_score,
                                "G_s": cr.growth_score,
                                "M_s": cr.movement_score,
                                "B_s": cr.bottleneck_score,
                            },
                            rf_category=rf_cat.value,
                            rf_probabilities=rf_probs,
                            final_risk=final_cat.value,
                            estimated_time_to_critical_min=ttc,
                            guard_directive=directive,
                        )
                    )

                rep = SurgeSenseFrameReport(
                    frame_index=sampled,
                    timestamp=round(ts, 3),
                    total_people=len(native_dets),
                    overall_risk_score=round(overall_score, 2),
                    overall_risk=overall_risk.value,
                    estimated_time_to_critical_min=min_ttc,
                    bottleneck_zones=sum(1 for z in zone_preds if z.bottleneck_detected),
                    zones=zone_preds,
                    alerts=alerts,
                )
                reports.append(rep)

                if save_annotated_video_path is not None or save_snapshot_path is not None:
                    rendered = self._render_prediction_frame(frame_bgr, native_dets, rep)
                    if save_annotated_video_path is not None:
                        if writer is None:
                            save_annotated_video_path.parent.mkdir(parents=True, exist_ok=True)
                            rh, rw = rendered.shape[:2]
                            out_fps = max(fps / max(frame_stride, 1), 8.0)
                            writer = _H264VideoWriter(
                                save_annotated_video_path,
                                rw,
                                rh,
                                out_fps,
                            )
                        writer.write(rendered)
                    if save_snapshot_path is not None:
                        if sampled >= min(max_frames, 4):
                            if best_snapshot is None or rep.overall_risk_score >= best_snapshot[0]:
                                best_snapshot = (rep.overall_risk_score, rendered)
                        elif best_snapshot is None:
                            best_snapshot = (rep.overall_risk_score, rendered)
        finally:
            cap.release()
            if writer is not None:
                writer.release()

        if save_snapshot_path is not None and best_snapshot is not None:
            save_snapshot_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(save_snapshot_path), best_snapshot[1])

        if save_report_path is not None and reports:
            save_report_path.parent.mkdir(parents=True, exist_ok=True)
            peak_rep = max(reports, key=lambda r: r.overall_risk_score)
            payload = {
                "video_path": str(video_path),
                "frames_analyzed": len(reports),
                "avg_people_per_frame": round(
                    sum(r.total_people for r in reports) / len(reports), 1
                ),
                "latest_frame": asdict(reports[-1]),
                "peak_risk_frame": asdict(peak_rep),
            }
            save_report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return reports
