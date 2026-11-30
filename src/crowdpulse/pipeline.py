"""End-to-end CrowdPulse processing pipeline combining vision, analytics, CROWD-RISE, and Random Forest."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from crowdpulse.analytics import CrowdAnalyzer, Detection, TrackKinematics, ZoneMetrics
from crowdpulse.config import DEFAULT_ZONES, RiskLevel, ZoneConfig
from crowdpulse.crowd_rise import CrowdRiseEngine, CrowdRiseResult
from crowdpulse.detector import BaseDetector
from crowdpulse.heatmap import HeatmapGenerator
from crowdpulse.rf_model import RFPrediction, RiskPredictor, combine_risk_decisions


@dataclass
class ZoneAssessment:
    """Complete risk assessment for a single monitoring zone."""

    metrics: ZoneMetrics
    crowd_rise: CrowdRiseResult
    rf_prediction: RFPrediction
    final_risk: RiskLevel
    alert: str | None


@dataclass
class FrameResult:
    """Outputs produced by CrowdPulse for a single processed frame."""

    frame_index: int
    timestamp: float
    annotated_frame_rgb: np.ndarray
    heatmap_grid: np.ndarray
    heatmap_overlay_rgb: np.ndarray
    zone_assessments: list[ZoneAssessment]
    total_people: int
    overall_risk: RiskLevel
    alerts: list[str]


class CrowdPulsePipeline:
    """Orchestrates detection, zone analytics, CROWD-RISE, Random Forest, and heatmap generation."""

    def __init__(
        self,
        detector: BaseDetector | None = None,
        zones: tuple[ZoneConfig, ...] = DEFAULT_ZONES,
        decision_policy: str = "conservative",
        heatmap_window: int = 30,
    ) -> None:
        self.detector = detector
        self.zones = zones
        self.decision_policy = decision_policy
        self.analyzer = CrowdAnalyzer(zones=zones)
        self.crowd_rise = CrowdRiseEngine()
        self.rf_predictor = RiskPredictor()
        self.heatmap = HeatmapGenerator(window_size=heatmap_window)
        self._frame_index = 0

    def reset(self) -> None:
        """Reset temporal analytics and heatmap state."""
        self.analyzer.reset()
        self.heatmap.reset()
        self._frame_index = 0

    def process_frame(self, frame_bgr: np.ndarray, timestamp: float) -> FrameResult:
        """Run detection on frame_bgr and process the full CrowdPulse pipeline."""
        if self.detector is None:
            raise ValueError("No detector configured; call process_frame_with_detections instead.")
        detections = self.detector.detect_and_track(frame_bgr)
        return self.process_frame_with_detections(frame_bgr, detections, timestamp)

    def process_frame_with_detections(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        timestamp: float,
    ) -> FrameResult:
        """Process a frame given pre-computed detections (e.g., from simulator or detector)."""
        self._frame_index += 1
        height, width = frame_bgr.shape[:2]

        zone_metrics_list, kinematics = self.analyzer.update(
            detections, width, height, timestamp
        )
        heatmap_grid = self.heatmap.update(detections, width, height)
        overlay_bgr = self.heatmap.render_overlay(frame_bgr, heatmap_grid)

        assessments: list[ZoneAssessment] = []
        alerts: list[str] = []
        overall_risk = RiskLevel.LOW

        for zm in zone_metrics_list:
            cr_res = self.crowd_rise.score(zm)
            rf_res = self.rf_predictor.predict(zm)
            final_risk = combine_risk_decisions(
                cr_res.category, rf_res.category, policy=self.decision_policy
            )
            if final_risk.severity > overall_risk.severity:
                overall_risk = final_risk

            alert_msg: str | None = None
            if final_risk in (RiskLevel.HIGH, RiskLevel.CRITICAL):
                alert_msg = (
                    f"{final_risk.value} RISK in {zm.zone_name}: "
                    f"{zm.people_count} people (D={zm.density:.2f}/m2, "
                    f"CROWD-RISE={cr_res.total_score:.1f}, RF={rf_res.category.value})"
                )
                alerts.append(alert_msg)

            assessments.append(
                ZoneAssessment(
                    metrics=zm,
                    crowd_rise=cr_res,
                    rf_prediction=rf_res,
                    final_risk=final_risk,
                    alert=alert_msg,
                )
            )

        annotated_bgr = self._annotate_frame(
            frame_bgr, detections, kinematics, assessments, overall_risk
        )

        return FrameResult(
            frame_index=self._frame_index,
            timestamp=timestamp,
            annotated_frame_rgb=cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
            heatmap_grid=heatmap_grid,
            heatmap_overlay_rgb=cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB),
            zone_assessments=assessments,
            total_people=len(detections),
            overall_risk=overall_risk,
            alerts=alerts,
        )

    def _annotate_frame(
        self,
        frame_bgr: np.ndarray,
        detections: list[Detection],
        kinematics: list[TrackKinematics],
        assessments: list[ZoneAssessment],
        overall_risk: RiskLevel,
    ) -> np.ndarray:
        canvas = frame_bgr.copy()
        height, width = canvas.shape[:2]
        kin_map = {k.track_id: k for k in kinematics}

        # Draw zone borders & labels
        for zone, assessment in zip(self.zones, assessments):
            x1, y1, x2, y2 = zone.to_pixel_bounds(width, height)
            color = assessment.final_risk.color_bgr
            cv2.rectangle(canvas, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), color, 2)
            label = (
                f"{zone.name} | N={assessment.metrics.people_count} | "
                f"{assessment.final_risk.value} ({assessment.crowd_rise.total_score:.0f})"
            )
            cv2.rectangle(canvas, (x1 + 2, y1 + 2), (min(x1 + 360, x2 - 2), y1 + 26), (20, 22, 26), -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 8, y1 + 19),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        # Draw bounding boxes, tracking IDs, and velocity arrows
        for det in detections:
            x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (56, 189, 248), 1)
            cv2.putText(
                canvas,
                f"#{det.track_id}",
                (x1, max(y1 - 4, 12)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (224, 242, 254),
                1,
                cv2.LINE_AA,
            )
            kin = kin_map.get(det.track_id)
            if kin is not None and kin.speed > 0.15:
                end_x = int(round(kin.x + kin.vx * 12))
                end_y = int(round(kin.y + kin.vy * 12))
                cv2.arrowedLine(
                    canvas,
                    (int(round(kin.x)), int(round(kin.y))),
                    (end_x, end_y),
                    (74, 222, 128),
                    1,
                    tipLength=0.35,
                )

        # Overall status banner at bottom-left
        banner = f"CrowdPulse | Frame #{self._frame_index} | Total: {len(detections)} | Overall: {overall_risk.value}"
        cv2.rectangle(canvas, (8, height - 32), (460, height - 6), (15, 23, 42), -1)
        cv2.putText(
            canvas,
            banner,
            (14, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            overall_risk.color_bgr,
            1,
            cv2.LINE_AA,
        )
        return canvas
