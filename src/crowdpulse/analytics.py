"""Mathematical crowd analytics: density, growth rate, speed, direction, acceleration, flow."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from crowdpulse.config import DEFAULT_ZONES, ZoneConfig


@dataclass(frozen=True)
class Detection:
    """Single detected and tracked human in a video frame."""

    track_id: int
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2)
    confidence: float = 1.0

    @property
    def center(self) -> tuple[float, float]:
        """Bounding-box center coordinates: x_c = (x1 + x2)/2, y_c = (y1 + y2)/2."""
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


@dataclass
class TrackKinematics:
    """Instantaneous kinematics for a tracked person."""

    track_id: int
    x: float
    y: float
    vx: float
    vy: float
    speed: float
    direction_rad: float
    acceleration: float


@dataclass
class ZoneMetrics:
    """Computed crowd analytics for a single monitoring zone."""

    zone_id: str
    zone_name: str
    people_count: int
    density: float  # D = N / A (people per m^2)
    growth_rate: float  # G = (N_t - N_{t-1}) / dt (people per sec)
    avg_speed: float  # S = sqrt((x2-x1)^2 + (y2-y1)^2) / dt (px/s, normalized or raw)
    avg_direction_deg: float  # theta = atan2(vy, vx) in degrees
    flow_score: float  # [0, 1] directional turbulence / disorder
    acceleration: float  # a = (S_t - S_{t-1}) / dt
    bottleneck_indicator: float  # [0, 1] congestion / stall indicator


@dataclass
class _TrackState:
    x: float
    y: float
    speed: float
    timestamp: float


@dataclass
class _ZonePrevState:
    people_count: int
    avg_speed: float
    timestamp: float


class CrowdAnalyzer:
    """Extracts per-zone crowd metrics from tracked detections across frames."""

    def __init__(
        self,
        zones: tuple[ZoneConfig, ...] = DEFAULT_ZONES,
        px_per_meter: float = 40.0,
        high_density_ref: float = 2.0,
        stall_speed_ref: float = 0.6,
    ) -> None:
        self.zones = zones
        self.px_per_meter = max(px_per_meter, 1.0)
        self.high_density_ref = high_density_ref
        self.stall_speed_ref = stall_speed_ref
        self._track_states: dict[int, _TrackState] = {}
        self._zone_prev: dict[str, _ZonePrevState] = {}

    def reset(self) -> None:
        """Clear temporal tracking and zone history."""
        self._track_states.clear()
        self._zone_prev.clear()

    def update(
        self,
        detections: list[Detection],
        frame_width: int,
        frame_height: int,
        timestamp: float,
    ) -> tuple[list[ZoneMetrics], list[TrackKinematics]]:
        """Compute per-zone metrics and individual track kinematics for the current frame."""
        kinematics_by_id: dict[int, TrackKinematics] = {}

        for det in detections:
            xc, yc = det.center
            prev = self._track_states.get(det.track_id)
            if prev is not None and timestamp > prev.timestamp:
                dt = timestamp - prev.timestamp
                dx = (xc - prev.x) / self.px_per_meter
                dy = (yc - prev.y) / self.px_per_meter
                vx = dx / dt
                vy = dy / dt
                speed = math.hypot(dx, dy) / dt
                direction = math.atan2(vy, vx)
                accel = (speed - prev.speed) / dt
            else:
                vx = 0.0
                vy = 0.0
                speed = 0.0
                direction = 0.0
                accel = 0.0

            self._track_states[det.track_id] = _TrackState(
                x=xc, y=yc, speed=speed, timestamp=timestamp
            )
            kinematics_by_id[det.track_id] = TrackKinematics(
                track_id=det.track_id,
                x=xc,
                y=yc,
                vx=vx,
                vy=vy,
                speed=speed,
                direction_rad=direction,
                acceleration=accel,
            )

        zone_metrics: list[ZoneMetrics] = []
        for zone in self.zones:
            zone_dets = [
                d
                for d in detections
                if zone.contains_point(d.center[0], d.center[1], frame_width, frame_height)
            ]
            n_people = len(zone_dets)
            density = n_people / max(zone.area_m2, 1e-6)

            prev_z = self._zone_prev.get(zone.zone_id)
            if prev_z is not None and timestamp > prev_z.timestamp:
                dt_z = timestamp - prev_z.timestamp
                growth_rate = (n_people - prev_z.people_count) / dt_z
            else:
                dt_z = 1.0
                growth_rate = 0.0

            zone_kin = [kinematics_by_id[d.track_id] for d in zone_dets]
            if zone_kin:
                speeds = np.array([k.speed for k in zone_kin], dtype=float)
                avg_speed = float(np.mean(speeds))
                vx_arr = np.array([k.vx for k in zone_kin], dtype=float)
                vy_arr = np.array([k.vy for k in zone_kin], dtype=float)
                mean_vx = float(np.mean(vx_arr))
                mean_vy = float(np.mean(vy_arr))
                avg_dir_deg = math.degrees(math.atan2(mean_vy, mean_vx))

                # Flow disorder: 0 = uniform laminar flow, 1 = chaotic/opposing directions
                norms = np.hypot(vx_arr, vy_arr)
                moving_mask = norms > 0.05
                if np.any(moving_mask):
                    unit_vx = vx_arr[moving_mask] / norms[moving_mask]
                    unit_vy = vy_arr[moving_mask] / norms[moving_mask]
                    coherence = math.hypot(float(np.mean(unit_vx)), float(np.mean(unit_vy)))
                    flow_score = float(np.clip(1.0 - coherence, 0.0, 1.0))
                else:
                    flow_score = 0.0
            else:
                avg_speed = 0.0
                avg_dir_deg = 0.0
                flow_score = 0.0

            if prev_z is not None and timestamp > prev_z.timestamp:
                acceleration = (avg_speed - prev_z.avg_speed) / dt_z
            else:
                acceleration = 0.0

            # Bottleneck indicator: high density combined with stalled/slow movement or turbulence
            density_factor = min(density / self.high_density_ref, 1.0)
            stall_factor = (
                max(0.0, 1.0 - (avg_speed / self.stall_speed_ref))
                if n_people > 0
                else 0.0
            )
            bottleneck_indicator = float(
                np.clip(0.55 * density_factor * stall_factor + 0.45 * density_factor * flow_score, 0.0, 1.0)
            )

            self._zone_prev[zone.zone_id] = _ZonePrevState(
                people_count=n_people,
                avg_speed=avg_speed,
                timestamp=timestamp,
            )

            zone_metrics.append(
                ZoneMetrics(
                    zone_id=zone.zone_id,
                    zone_name=zone.name,
                    people_count=n_people,
                    density=density,
                    growth_rate=growth_rate,
                    avg_speed=avg_speed,
                    avg_direction_deg=avg_dir_deg,
                    flow_score=flow_score,
                    acceleration=acceleration,
                    bottleneck_indicator=bottleneck_indicator,
                )
            )

        return zone_metrics, list(kinematics_by_id.values())
