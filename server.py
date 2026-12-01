"""Part 4 — Starlette Live API Server & Static Web Dashboard Host for CrowdPulse."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile

import anyio
import pandas as pd
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.cors import CORSMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.analytics import ZoneMetrics
from crowdpulse.config import DATA_DIR, RiskLevel
from crowdpulse.crowd_rise import CrowdRiseEngine
from crowdpulse.predictor import StampedePredictionSystem
from crowdpulse.rf_model import FEATURE_COLUMNS, combine_risk_decisions
from crowdpulse.surgesense import (
    SURGESENSE_FEATURES_CSV,
    SURGESENSE_MEMORY_NPZ,
    SURGESENSE_ZONES,
    SurgeSenseAI,
)

DOCS_DIR = ROOT_DIR / "docs"
DOCS_DIR.mkdir(parents=True, exist_ok=True)
VALID_POLICIES = ("conservative", "average", "rf_primary")


def _resolve_existing(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _load_video_snapshot() -> dict | None:
    snap_path = _resolve_existing(
        [
            Path(r"D:\CrowdPulse\data\surgesense_predictions.json"),
            DATA_DIR / "surgesense_predictions.json",
            DOCS_DIR / "assets" / "surgesense_predictions.json",
        ]
    )
    if snap_path is None:
        return None
    try:
        return json.loads(snap_path.read_text(encoding="utf-8"))
    except Exception:
        return None


@dataclass
class _ServerState:
    features_df: pd.DataFrame | None = None
    memory_path: Path | None = None
    systems: dict[str, StampedePredictionSystem] | None = None
    reports: dict[str, dict] | None = None
    snapshot: dict | None = None

    def ensure_ready(self, policy: str = "conservative") -> tuple[StampedePredictionSystem, dict]:
        safe_policy = policy if policy in VALID_POLICIES else "conservative"
        if self.systems is None:
            self.systems = {}
        if self.reports is None:
            self.reports = {}

        if self.features_df is None:
            csv_path = _resolve_existing(
                [
                    Path(r"D:\CrowdPulse\data\surgesense_video_features.csv"),
                    SURGESENSE_FEATURES_CSV,
                ]
            )
            if csv_path is None:
                raise FileNotFoundError(
                    "surgesense_video_features.csv not found; run surgesense_cli.py first."
                )
            self.features_df = pd.read_csv(csv_path)
            self.memory_path = _resolve_existing(
                [
                    Path(r"D:\CrowdPulse\models\surgesense_bottleneck_map.npz"),
                    SURGESENSE_MEMORY_NPZ,
                ]
            )
            self.snapshot = _load_video_snapshot()

        if safe_policy not in self.systems:
            sys_obj = StampedePredictionSystem(decision_policy=safe_policy)
            sys_obj.evaluate_and_train(
                self.features_df, model_path=None, metrics_path=None
            )
            report = sys_obj.forecast_zones(
                features_df=self.features_df,
                source="12269404_2320_1080_30fps.mp4",
                historical_memory_path=self.memory_path,
            )
            self.systems[safe_policy] = sys_obj
            self.reports[safe_policy] = report.to_dict()

        return self.systems[safe_policy], self.reports[safe_policy]


_STATE = _ServerState()


async def api_health(request: Request) -> JSONResponse:
    sys_obj, _ = await anyio.to_thread.run_sync(_STATE.ensure_ready, "conservative")
    assert sys_obj.evaluation is not None
    ev = sys_obj.evaluation
    return JSONResponse(
        {
            "status": "online",
            "mode": "live-backend",
            "engine": "SurgeSense AI (RandomForest + CROWD-RISE)",
            "cv_folds": ev.cv_folds,
            "cv_accuracy_pct": round(ev.cv_accuracy_mean * 100.0, 2),
            "cv_std_pct": round(ev.cv_accuracy_std * 100.0, 2),
            "holdout_accuracy_pct": round(ev.holdout_accuracy * 100.0, 2),
            "real_rows": ev.n_real_rows,
            "zones_count": len(SURGESENSE_ZONES),
        }
    )


async def api_dashboard_data(request: Request) -> JSONResponse:
    policy = request.query_params.get("policy", "conservative")
    if policy not in VALID_POLICIES:
        policy = "conservative"
    _, report_dict = await anyio.to_thread.run_sync(_STATE.ensure_ready, policy)
    return JSONResponse(
        {
            "mode": "live-backend",
            "policy": policy,
            "report": report_dict,
            "latest_video_snapshot": _STATE.snapshot,
        }
    )


def _predict_single(payload: dict) -> dict:
    policy = str(payload.get("policy", "conservative"))
    if policy not in VALID_POLICIES:
        policy = "conservative"

    sys_obj, _ = _STATE.ensure_ready("conservative")
    assert sys_obj.rf_model is not None

    density = float(payload.get("density", 1.2))
    growth_rate = float(payload.get("growth_rate", 0.0))
    speed = float(payload.get("speed", 0.9))
    flow_score = float(payload.get("flow_score", 0.45))
    acceleration = float(payload.get("acceleration", 0.0))
    bottleneck = float(payload.get("bottleneck", 0.25))
    hist_choke_pct = float(payload.get("hist_choke_pct", bottleneck * 100.0))

    zm = ZoneMetrics(
        zone_id="sandbox",
        zone_name="Interactive Zone",
        people_count=max(0, int(round(density * 15.0))),
        density=density,
        growth_rate=growth_rate,
        avg_speed=speed,
        avg_direction_deg=0.0,
        flow_score=flow_score,
        acceleration=acceleration,
        bottleneck_indicator=bottleneck,
    )
    cr_res = CrowdRiseEngine().score(zm)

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
    probs_arr = sys_obj.rf_model.predict_proba(row_df)[0]
    rf_probs = {
        str(cls): round(float(prob), 4)
        for cls, prob in zip(sys_obj.rf_model.classes_, probs_arr)
    }
    best_idx = int(probs_arr.argmax())
    rf_cat = RiskLevel(str(sys_obj.rf_model.classes_[best_idx]))
    final_cat = combine_risk_decisions(cr_res.category, rf_cat, policy=policy)
    prob_pct = sys_obj._stampede_probability(
        rf_probs, cr_res.total_score, hist_choke_pct
    )

    return {
        "policy": policy,
        "crowd_rise_score": cr_res.total_score,
        "crowd_rise_subscores": {
            "O_s": cr_res.occupancy_score,
            "G_s": cr_res.growth_score,
            "M_s": cr_res.movement_score,
            "B_s": cr_res.bottleneck_score,
        },
        "crowd_rise_category": cr_res.category.value,
        "rf_category": rf_cat.value,
        "rf_probabilities": rf_probs,
        "final_risk": final_cat.value,
        "stampede_probability_pct": prob_pct,
    }


async def api_rf_predict(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        if not isinstance(payload, dict):
            return JSONResponse({"error": "JSON object expected."}, status_code=400)
        result = await anyio.to_thread.run_sync(_predict_single, payload)
        return JSONResponse(result)
    except ValueError as exc:
        return JSONResponse({"error": f"Invalid numeric feature: {exc}"}, status_code=400)


def _analyze_uploaded_video(video_path: Path, filename: str, policy: str) -> dict:
    safe_policy = policy if policy in VALID_POLICIES else "conservative"
    extractor = SurgeSenseAI(decision_policy=safe_policy)
    df = extractor.extract_features_from_video(
        video_path=video_path,
        max_frames=8,
        frame_stride=12,
        save_csv_path=None,
        save_memory_path=None,
    )
    predictor = StampedePredictionSystem(decision_policy=safe_policy)
    predictor.evaluate_and_train(df, model_path=None, metrics_path=None)
    report = predictor.forecast_zones(
        features_df=df,
        source=filename,
        historical_memory_path=None,
    )
    return {"status": "ok", "mode": "live-video-analysis", "report": report.to_dict()}


async def api_analyze_video(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    policy = str(form.get("policy", "conservative"))
    if upload is None or not hasattr(upload, "read"):
        return JSONResponse({"error": "Multipart video field 'file' is required."}, status_code=400)

    raw_bytes = await upload.read()
    if not raw_bytes:
        return JSONResponse({"error": "Uploaded video file is empty."}, status_code=400)

    filename = getattr(upload, "filename", "uploaded_cctv.mp4") or "uploaded_cctv.mp4"
    tmp_file = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
    tmp_path = Path(tmp_file.name)
    try:
        tmp_file.write(raw_bytes)
        tmp_file.close()
        result = await anyio.to_thread.run_sync(
            _analyze_uploaded_video, tmp_path, filename, policy
        )
        return JSONResponse(result)
    except Exception as exc:
        return JSONResponse({"error": f"Video analysis failed: {exc}"}, status_code=500)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


routes = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/dashboard-data", api_dashboard_data, methods=["GET"]),
    Route("/api/rf-predict", api_rf_predict, methods=["POST"]),
    Route("/api/analyze-video", api_analyze_video, methods=["POST"]),
    Mount("/", app=StaticFiles(directory=str(DOCS_DIR), html=True), name="static"),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
]

@asynccontextmanager
async def _lifespan(_app: Starlette):
    """Pre-train & cache the conservative Random Forest engine so /api/health responds in <10ms."""
    await anyio.to_thread.run_sync(_STATE.ensure_ready, "conservative")
    yield


app = Starlette(routes=routes, middleware=middleware, lifespan=_lifespan)
