"""Configuration constants, zone definitions, and risk level mappings for CrowdPulse."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
DATASET_PATH = DATA_DIR / "crowdpulse_dataset.csv"
RF_MODEL_PATH = MODELS_DIR / "crowdpulse_rf.joblib"
RF_METRICS_PATH = MODELS_DIR / "rf_metrics.json"


class RiskLevel(str, Enum):
    """Four-tier crowd risk classification."""

    LOW = "LOW"
    MODERATE = "MODERATE"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"

    @property
    def severity(self) -> int:
        return _SEVERITY_ORDER[self]

    @property
    def color_hex(self) -> str:
        return _RISK_COLORS_HEX[self]

    @property
    def color_bgr(self) -> tuple[int, int, int]:
        return _RISK_COLORS_BGR[self]


_SEVERITY_ORDER = {
    RiskLevel.LOW: 0,
    RiskLevel.MODERATE: 1,
    RiskLevel.HIGH: 2,
    RiskLevel.CRITICAL: 3,
}

_RISK_COLORS_HEX = {
    RiskLevel.LOW: "#22c55e",
    RiskLevel.MODERATE: "#eab308",
    RiskLevel.HIGH: "#f97316",
    RiskLevel.CRITICAL: "#ef4444",
}

_RISK_COLORS_BGR = {
    RiskLevel.LOW: (94, 197, 34),
    RiskLevel.MODERATE: (8, 179, 234),
    RiskLevel.HIGH: (22, 115, 249),
    RiskLevel.CRITICAL: (68, 68, 239),
}


@dataclass(frozen=True)
class ZoneConfig:
    """Monitoring zone defined in normalized [0, 1] frame coordinates."""

    zone_id: str
    name: str
    x1_norm: float
    y1_norm: float
    x2_norm: float
    y2_norm: float
    area_m2: float = 25.0

    def to_pixel_bounds(self, width: int, height: int) -> tuple[int, int, int, int]:
        """Convert normalized bounds to integer pixel coordinates (x1, y1, x2, y2)."""
        return (
            int(round(self.x1_norm * width)),
            int(round(self.y1_norm * height)),
            int(round(self.x2_norm * width)),
            int(round(self.y2_norm * height)),
        )

    def contains_point(self, x: float, y: float, width: int, height: int) -> bool:
        """Return True if pixel point (x, y) falls inside this zone."""
        x1, y1, x2, y2 = self.to_pixel_bounds(width, height)
        return x1 <= x <= x2 and y1 <= y <= y2


DEFAULT_ZONES: tuple[ZoneConfig, ...] = (
    ZoneConfig("zone_a", "Zone A: Entrance", 0.0, 0.0, 0.5, 0.5, area_m2=25.0),
    ZoneConfig("zone_b", "Zone B: Main Concourse", 0.5, 0.0, 1.0, 0.5, area_m2=30.0),
    ZoneConfig("zone_c", "Zone C: Corridor Bottleneck", 0.0, 0.5, 0.5, 1.0, area_m2=18.0),
    ZoneConfig("zone_d", "Zone D: Exit Gate", 0.5, 0.5, 1.0, 1.0, area_m2=22.0),
)


@dataclass(frozen=True)
class CrowdRiseWeights:
    """Prototype weights for the CROWD-RISE risk-scoring formula."""

    occupancy: float = 0.40
    growth: float = 0.30
    movement: float = 0.20
    bottleneck: float = 0.10
