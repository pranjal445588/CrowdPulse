"""Phase 1 — Video & Vision Processing for CrowdPulse.

Provides:
1. Perspective 6-Zone polygon mapping & non-walkable ROI masking
2. Black-and-White Foreground Masking (MOG2 + static-crowd retention + detection reinforcement)
3. Dense Optical Flow (Farneback movement speed, direction & streak visualization)
4. Sliding-window Thermal Heatmap + Historical Bottleneck Memory accumulation
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from crowdpulse.analytics import Detection


@dataclass(frozen=True)
class PolygonZone:
    """Monitoring zone defined as a normalized polygon [(x_norm, y_norm), ...]."""

    zone_id: str
    name: str
    subtitle: str
    polygon_norm: tuple[tuple[float, float], ...]
    area_m2: float = 24.0

    def to_pixel_polygon(self, width: int, height: int) -> np.ndarray:
        """Return Nx2 int32 pixel array for OpenCV polygon operations."""
        pts = [
            [int(round(x * width)), int(round(y * height))]
            for x, y in self.polygon_norm
        ]
        return np.array(pts, dtype=np.int32)

    def bounding_rect(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Return (x, y, w, h) pixel bounding box clipped to frame dimensions."""
        poly = self.to_pixel_polygon(width, height)
        x, y, w, h = cv2.boundingRect(poly)
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        w = max(1, min(w, width - x))
        h = max(1, min(h, height - y))
        return x, y, w, h


# Default 6-Zone Perspective Layout matching the CrowdPulse Command Center design
DEFAULT_PERSPECTIVE_ZONES: tuple[PolygonZone, ...] = (
    PolygonZone(
        "zone_1",
        "Zone 1",
        "Entrance",
        ((0.20, 0.20), (0.41, 0.20), (0.37, 0.50), (0.13, 0.50)),
        area_m2=25.0,
    ),
    PolygonZone(
        "zone_2",
        "Zone 2",
        "Main Walkway",
        ((0.42, 0.20), (0.63, 0.20), (0.65, 0.50), (0.38, 0.50)),
        area_m2=30.0,
    ),
    PolygonZone(
        "zone_3",
        "Zone 3",
        "Open Area",
        ((0.64, 0.20), (0.83, 0.20), (0.90, 0.50), (0.66, 0.50)),
        area_m2=35.0,
    ),
    PolygonZone(
        "zone_4",
        "Zone 4",
        "Staircase",
        ((0.12, 0.52), (0.37, 0.52), (0.32, 0.93), (0.05, 0.93)),
        area_m2=18.0,
    ),
    PolygonZone(
        "zone_5",
        "Zone 5",
        "Gate",
        ((0.38, 0.52), (0.65, 0.52), (0.70, 0.93), (0.33, 0.93)),
        area_m2=20.0,
    ),
    PolygonZone(
        "zone_6",
        "Zone 6",
        "Exit",
        ((0.66, 0.52), (0.90, 0.52), (0.97, 0.93), (0.71, 0.93)),
        area_m2=22.0,
    ),
)


@dataclass
class ZoneVisionData:
    """Phase 1 vision telemetry extracted per zone for SurgeSense AI."""

    zone_id: str
    name: str
    subtitle: str
    occupancy_pct: float  # 0-100% foreground coverage inside walkable zone mask
    growth_pct_per_min: float  # Rate of change in occupancy (%/min)
    speed_px_per_frame: float  # Optical flow magnitude inside crowd mask
    flow_disorder: float  # [0, 1] directional variance (counter-flow / chaos)
    bottleneck_detected: bool  # High occupancy + low speed or high turbulence
    historical_match_pct: float  # Overlap with historical choke-point memory (0-100%)
    bw_mask_crop_rgb: np.ndarray  # Selected-zone B&W Foreground Mask visual
    flow_crop_rgb: np.ndarray  # Selected-zone Optical Flow visual
    heatmap_crop_rgb: np.ndarray  # Selected-zone Thermal Heatmap visual
    people_count: int = 0  # N detected inside zone
    density: float = 0.0  # D = N / A (people per m^2)


@dataclass
class VisionFrameOutput:
    """Complete Phase 1 output for a single CCTV video frame."""

    frame_index: int
    timestamp: float
    annotated_cctv_rgb: np.ndarray
    full_bw_mask: np.ndarray
    full_heatmap_grid: np.ndarray
    zones: list[ZoneVisionData]
    total_people: int = 0
    detections: list[Detection] = field(default_factory=list)


class ForegroundMasker:
    """Extracts occlusion-proof B&W crowd masks combining motion, MOG2, and crowd texture."""

    def __init__(self, retention_decay: float = 0.78) -> None:
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=180, varThreshold=48, detectShadows=False
        )
        self.retention_decay = retention_decay
        self._retained_float: np.ndarray | None = None
        self._call_count = 0
        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def reset(self) -> None:
        self._retained_float = None
        self._call_count = 0

    def apply(
        self, frame_bgr: np.ndarray, walkable_roi_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Return uint8 binary crowd mask (255 = crowd silhouettes, 0 = floor/masked)."""
        self._call_count += 1
        lr = 0.35 if self._call_count <= 3 else 0.015
        raw_fg = self.bg_subtractor.apply(frame_bgr, learningRate=lr)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 55, 135)
        edge_blobs = cv2.dilate(edges, self._open_kernel, iterations=1)

        cleaned_fg = cv2.morphologyEx(raw_fg, cv2.MORPH_OPEN, self._open_kernel)
        combined = cv2.bitwise_and(
            cleaned_fg, cv2.bitwise_or(edge_blobs, cv2.erode(cleaned_fg, self._open_kernel))
        )
        combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, self._close_kernel)

        fg_norm = combined.astype(np.float32) / 255.0
        if self._call_count <= 2:
            # Suppress Frame 1-2 MOG2 initialization flash while background adapts
            self._retained_float = np.zeros_like(fg_norm)
        elif self._retained_float is None or self._retained_float.shape != fg_norm.shape:
            self._retained_float = fg_norm
        else:
            self._retained_float = np.maximum(
                fg_norm, self._retained_float * self.retention_decay
            )

        binary = np.where(self._retained_float >= 0.42, 255, 0).astype(np.uint8)
        if walkable_roi_mask is not None:
            binary = cv2.bitwise_and(binary, walkable_roi_mask)
        return binary


class OpticalFlowSensor:
    """Computes dense Farneback optical flow magnitude, direction, and streak visuals."""

    def __init__(self) -> None:
        self._prev_gray: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_gray = None

    def compute(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (magnitude, angle_rad, flow_vis_rgb)."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            zeros = np.zeros((h, w), dtype=np.float32)
            return zeros, zeros, np.zeros((h, w, 3), dtype=np.uint8)

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_gray,
            gray,
            None,
            pyr_scale=0.5,
            levels=2,
            winsize=13,
            iterations=2,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        self._prev_gray = gray
        mag, ang = cv2.cartToPolar(flow[..., 0], flow[..., 1])

        hsv = np.zeros((h, w, 3), dtype=np.uint8)
        hsv[..., 0] = (ang * 180.0 / np.pi / 2.0).astype(np.uint8)
        hsv[..., 1] = 255
        hsv[..., 2] = np.clip(mag * 38.0, 0, 255).astype(np.uint8)
        flow_rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        return mag, ang, flow_rgb


class HistoricalBottleneckMemory:
    """Stores and queries persistent camera-specific bottleneck heatmaps from past CCTV footage."""

    def __init__(self, grid_shape: tuple[int, int] = (72, 128)) -> None:
        self.grid_shape = grid_shape
        self.bottleneck_grid = np.zeros(grid_shape, dtype=np.float32)
        self.frames_recorded = 0

    def record_frame(self, bw_mask: np.ndarray, flow_mag: np.ndarray) -> None:
        """Accumulate pixels that have crowd presence AND slow/stalled movement."""
        small_mask = (
            cv2.resize(
                bw_mask, (self.grid_shape[1], self.grid_shape[0]), interpolation=cv2.INTER_AREA
            ).astype(np.float32)
            / 255.0
        )
        small_speed = cv2.resize(
            flow_mag, (self.grid_shape[1], self.grid_shape[0]), interpolation=cv2.INTER_AREA
        )
        stall_weight = np.clip(1.0 - (small_speed / 2.5), 0.15, 1.0)
        self.bottleneck_grid += small_mask * stall_weight
        self.frames_recorded += 1

    def normalized_map(self) -> np.ndarray:
        """Return [0, 1] normalized historical choke-point map."""
        peak = float(np.max(self.bottleneck_grid))
        if peak <= 1e-6:
            return np.zeros_like(self.bottleneck_grid)
        return np.clip(self.bottleneck_grid / peak, 0.0, 1.0)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            bottleneck_grid=self.bottleneck_grid,
            frames_recorded=np.array([self.frames_recorded]),
        )

    @classmethod
    def load(cls, path: Path) -> HistoricalBottleneckMemory:
        data = np.load(path)
        grid = data["bottleneck_grid"]
        mem = cls(grid_shape=(grid.shape[0], grid.shape[1]))
        mem.bottleneck_grid = grid.astype(np.float32)
        mem.frames_recorded = int(data["frames_recorded"][0])
        return mem


class VideoVisionProcessor:
    """Phase 1 orchestrator: ingests CCTV frames and produces 6-zone vision & sensor crops."""

    def __init__(
        self,
        zones: tuple[PolygonZone, ...] = DEFAULT_PERSPECTIVE_ZONES,
        blocked_rois_norm: list[tuple[tuple[float, float], ...]] | None = None,
        heatmap_window: int = 25,
        historical_memory: HistoricalBottleneckMemory | None = None,
    ) -> None:
        self.zones = zones
        self.blocked_rois_norm = blocked_rois_norm or []
        self.masker = ForegroundMasker()
        self.flow_sensor = OpticalFlowSensor()
        self.heatmap_window = heatmap_window
        self._heat_history: deque[np.ndarray] = deque(maxlen=heatmap_window)
        self.historical_memory = historical_memory or HistoricalBottleneckMemory()
        self._occ_history: dict[str, deque[tuple[float, float]]] = {}
        self._frame_idx = 0

    @staticmethod
    def resize_frame(frame_bgr: np.ndarray, max_proc_width: int = 960) -> np.ndarray:
        """Proportionally downscale large CCTV frames so detection & optical flow match coords."""
        raw_h, raw_w = frame_bgr.shape[:2]
        if raw_w <= max_proc_width:
            return frame_bgr
        scale = max_proc_width / float(raw_w)
        return cv2.resize(
            frame_bgr,
            (max_proc_width, max(1, int(round(raw_h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    def reset(self) -> None:
        self.masker.reset()
        self.flow_sensor.reset()
        self._heat_history.clear()
        self._occ_history.clear()
        self._frame_idx = 0

    def _build_walkable_mask(self, width: int, height: int) -> np.ndarray:
        mask = np.full((height, width), 255, dtype=np.uint8)
        for roi_norm in self.blocked_rois_norm:
            pts = np.array(
                [[int(round(x * width)), int(round(y * height))] for x, y in roi_norm],
                dtype=np.int32,
            )
            cv2.fillPoly(mask, [pts], 0)
        return mask

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: float,
        update_historical_memory: bool = False,
        max_proc_width: int = 960,
        detections: list[Detection] | None = None,
        draw_detections: bool = True,
    ) -> VisionFrameOutput:
        """Process a single BGR frame into 6-zone telemetry, sensor crops, and overlays."""
        self._frame_idx += 1
        frame_bgr = self.resize_frame(frame_bgr, max_proc_width=max_proc_width)
        height, width = frame_bgr.shape[:2]
        dets = list(detections) if detections else []

        walkable_mask = self._build_walkable_mask(width, height)
        bw_mask = self.masker.apply(frame_bgr, walkable_roi_mask=walkable_mask)

        # Reinforce B&W mask with detected human silhouettes so stationary tracked people never vanish
        if dets:
            det_mask = np.zeros((height, width), dtype=np.uint8)
            for det in dets:
                x1, y1, x2, y2 = det.bbox
                cx = int(round((x1 + x2) / 2.0))
                cy = int(round((y1 + y2) / 2.0))
                rx = max(2, int(round((x2 - x1) * 0.42)))
                ry = max(2, int(round((y2 - y1) * 0.46)))
                cv2.ellipse(det_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
            det_mask = cv2.bitwise_and(det_mask, walkable_mask)
            bw_mask = cv2.bitwise_or(bw_mask, det_mask)

        flow_mag, flow_ang, flow_vis_rgb = self.flow_sensor.compute(frame_bgr)

        if update_historical_memory:
            self.historical_memory.record_frame(bw_mask, flow_mag)

        small_fg = (
            cv2.resize(bw_mask, (128, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
            / 255.0
        )
        self._heat_history.append(small_fg)
        heat_grid = cv2.GaussianBlur(np.sum(self._heat_history, axis=0), (5, 5), 1.2)
        max_h = max(float(np.max(heat_grid)), 1e-5)
        heat_norm_u8 = np.clip((heat_grid / max_h) * 255.0, 0, 255).astype(np.uint8)
        heat_full_bgr = cv2.applyColorMap(
            cv2.resize(heat_norm_u8, (width, height), interpolation=cv2.INTER_CUBIC),
            cv2.COLORMAP_INFERNO,
        )
        heat_full_rgb = cv2.cvtColor(heat_full_bgr, cv2.COLOR_BGR2RGB)
        bw_full_rgb = cv2.cvtColor(bw_mask, cv2.COLOR_GRAY2RGB)

        hist_map_full = cv2.resize(
            self.historical_memory.normalized_map(),
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        zone_outputs: list[ZoneVisionData] = []
        annotated = frame_bgr.copy()

        # Draw bounding boxes & tracking IDs before zone pills for readability
        if draw_detections and dets:
            for det in dets:
                x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (248, 189, 56), 1)
                cv2.putText(
                    annotated,
                    f"#{det.track_id}",
                    (x1, max(y1 - 4, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (254, 242, 224),
                    1,
                    cv2.LINE_AA,
                )

        for zone in self.zones:
            poly_px = zone.to_pixel_polygon(width, height)
            zone_mask = np.zeros((height, width), dtype=np.uint8)
            cv2.fillPoly(zone_mask, [poly_px], 255)
            zone_walkable = cv2.bitwise_and(zone_mask, walkable_mask)

            walkable_px = max(int(np.count_nonzero(zone_walkable)), 1)
            crowd_in_zone = cv2.bitwise_and(bw_mask, zone_walkable)
            crowd_px = int(np.count_nonzero(crowd_in_zone))

            people_in_zone = sum(
                1
                for det in dets
                if cv2.pointPolygonTest(
                    poly_px, (float(det.center[0]), float(det.center[1])), False
                )
                >= 0
            )
            density = round(people_in_zone / max(zone.area_m2, 1e-6), 3)

            occ_pct = float(np.clip((crowd_px / walkable_px) * 110.0, 0.0, 99.0))

            # Growth rate in %/min across a 15-frame rolling window (>= 1s delta avoids 1/dt spikes)
            hist_q = self._occ_history.setdefault(zone.zone_id, deque(maxlen=15))
            if hist_q and (timestamp - hist_q[0][1]) >= 1.0:
                dt_min = (timestamp - hist_q[0][1]) / 60.0
                raw_rate = (occ_pct - hist_q[0][0]) / dt_min
                growth_per_min = float(np.clip(raw_rate, -60.0, 60.0))
            else:
                growth_per_min = 0.0
            hist_q.append((occ_pct, timestamp))

            active_pixels = crowd_in_zone > 0
            if np.any(active_pixels):
                speed_px = float(np.mean(flow_mag[active_pixels]))
                angles = flow_ang[active_pixels]
                coherence = float(
                    np.hypot(np.mean(np.cos(angles)), np.mean(np.sin(angles)))
                )
                flow_disorder = float(np.clip(1.0 - coherence, 0.0, 1.0))
            else:
                speed_px = 0.0
                flow_disorder = 0.0

            zone_hist_vals = hist_map_full[zone_walkable > 0]
            hist_match_pct = (
                float(np.mean(zone_hist_vals) * 100.0) if zone_hist_vals.size else 0.0
            )

            bottleneck = bool(
                occ_pct >= 65.0 and (speed_px <= 1.8 or flow_disorder >= 0.55)
            )

            rx, ry, rw, rh = zone.bounding_rect(width, height)
            bw_crop = cv2.resize(bw_full_rgb[ry : ry + rh, rx : rx + rw], (210, 96))
            flow_crop = cv2.resize(flow_vis_rgb[ry : ry + rh, rx : rx + rw], (210, 96))
            heat_crop = cv2.resize(heat_full_rgb[ry : ry + rh, rx : rx + rw], (210, 96))

            if occ_pct >= 80:
                bgr = (68, 68, 239)
            elif occ_pct >= 60:
                bgr = (22, 115, 249)
            elif occ_pct >= 35:
                bgr = (8, 179, 234)
            else:
                bgr = (94, 197, 34)

            overlay = annotated.copy()
            cv2.fillPoly(overlay, [poly_px], bgr)
            annotated = cv2.addWeighted(overlay, 0.22, annotated, 0.78, 0)
            cv2.polylines(annotated, [poly_px], isClosed=True, color=bgr, thickness=2)

            cx = int(np.mean(poly_px[:, 0]))
            cy = int(np.mean(poly_px[:, 1]))
            pill_w = 48 if people_in_zone > 0 else 38
            cv2.rectangle(annotated, (cx - pill_w, cy - 18), (cx + pill_w, cy + 18), (18, 24, 38), -1)
            cv2.putText(
                annotated,
                zone.name,
                (cx - 28, cy - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (235, 240, 245),
                1,
                cv2.LINE_AA,
            )
            sub_label = f"N={people_in_zone} | {occ_pct:.0f}%" if people_in_zone > 0 else f"{occ_pct:.0f}%"
            cv2.putText(
                annotated,
                sub_label,
                (cx - (36 if people_in_zone > 0 else 18), cy + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                bgr,
                1,
                cv2.LINE_AA,
            )

            zone_outputs.append(
                ZoneVisionData(
                    zone_id=zone.zone_id,
                    name=zone.name,
                    subtitle=zone.subtitle,
                    occupancy_pct=round(occ_pct, 1),
                    growth_pct_per_min=round(growth_per_min, 1),
                    speed_px_per_frame=round(speed_px, 2),
                    flow_disorder=round(flow_disorder, 3),
                    bottleneck_detected=bottleneck,
                    historical_match_pct=round(hist_match_pct, 1),
                    bw_mask_crop_rgb=bw_crop,
                    flow_crop_rgb=flow_crop,
                    heatmap_crop_rgb=heat_crop,
                    people_count=people_in_zone,
                    density=density,
                )
            )

        return VisionFrameOutput(
            frame_index=self._frame_idx,
            timestamp=timestamp,
            annotated_cctv_rgb=cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
            full_bw_mask=bw_mask,
            full_heatmap_grid=heat_grid,
            zones=zone_outputs,
            total_people=len(dets),
            detections=dets,
        )
