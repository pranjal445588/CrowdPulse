"""CROWD-RISE rule-based risk-scoring engine."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crowdpulse.analytics import ZoneMetrics
from crowdpulse.config import CrowdRiseWeights, RiskLevel


@dataclass(frozen=True)
class CrowdRiseResult:
    """Normalized sub-scores, total CROWD-RISE score (0-100), and risk category."""

    occupancy_score: float
    growth_score: float
    movement_score: float
    bottleneck_score: float
    total_score: float
    category: RiskLevel


class CrowdRiseEngine:
    """Computes R = 0.40*O_s + 0.30*G_s + 0.20*M_s + 0.10*B_s."""

    def __init__(
        self,
        weights: CrowdRiseWeights = CrowdRiseWeights(),
        max_density_ref: float = 2.5,  # people/m^2 corresponding to O_s = 100
        max_growth_ref: float = 3.0,  # people/sec corresponding to G_s = 100
        max_speed_ref: float = 3.0,  # m/s panic/rush speed reference
    ) -> None:
        self.weights = weights
        self.max_density_ref = max_density_ref
        self.max_growth_ref = max_growth_ref
        self.max_speed_ref = max_speed_ref

    @staticmethod
    def categorize(score: float) -> RiskLevel:
        """Map 0-100 CROWD-RISE score to prototype risk category."""
        if score <= 30.0:
            return RiskLevel.LOW
        if score <= 60.0:
            return RiskLevel.MODERATE
        if score <= 80.0:
            return RiskLevel.HIGH
        return RiskLevel.CRITICAL

    def score(self, metrics: ZoneMetrics) -> CrowdRiseResult:
        """Calculate normalized sub-scores and total CROWD-RISE score for a zone."""
        o_s = float(np.clip((metrics.density / self.max_density_ref) * 100.0, 0.0, 100.0))

        # Only positive crowd buildup increases growth risk; outflow reduces growth risk
        pos_growth = max(metrics.growth_rate, 0.0)
        g_s = float(np.clip((pos_growth / self.max_growth_ref) * 100.0, 0.0, 100.0))

        # Movement risk combines turbulent flow and abnormal speed/acceleration spikes
        speed_norm = float(np.clip(metrics.avg_speed / self.max_speed_ref, 0.0, 1.0))
        accel_norm = float(np.clip(abs(metrics.acceleration) / 2.5, 0.0, 1.0))
        m_s = float(
            np.clip(
                (0.50 * metrics.flow_score + 0.30 * speed_norm + 0.20 * accel_norm) * 100.0,
                0.0,
                100.0,
            )
        )

        b_s = float(np.clip(metrics.bottleneck_indicator * 100.0, 0.0, 100.0))

        total = (
            self.weights.occupancy * o_s
            + self.weights.growth * g_s
            + self.weights.movement * m_s
            + self.weights.bottleneck * b_s
        )
        total = float(np.clip(total, 0.0, 100.0))

        return CrowdRiseResult(
            occupancy_score=round(o_s, 2),
            growth_score=round(g_s, 2),
            movement_score=round(m_s, 2),
            bottleneck_score=round(b_s, 2),
            total_score=round(total, 2),
            category=self.categorize(total),
        )
