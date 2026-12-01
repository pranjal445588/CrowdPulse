"""Part 4 — Starlette Live API Server & Static Web Dashboard Host for CrowdPulse."""

from __future__ import annotations

import base64
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import time

import anyio
import cv2
import numpy as np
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
from crowdpulse.detector import BaseDetector, OpenCVHOGDetector
from crowdpulse.predictor import (
    DEFAULT_HORIZONS,
    HorizonForecast,
    StampedePredictionSystem,
    _build_maintenance_recommendation,
)
from crowdpulse.rf_model import FEATURE_COLUMNS, combine_risk_decisions
from crowdpulse.surgesense import (
    SURGESENSE_FEATURES_CSV,
    SURGESENSE_MEMORY_NPZ,
    SURGESENSE_ZONES,
    SurgeSenseAI,
    _YoloPredictTracker,
    _floor_anchor,
    degrees_to_heading,
    draw_corner_box,
    generate_guard_directive,
)
from crowdpulse.vision import ForegroundMasker, OpticalFlowSensor, VideoVisionProcessor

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


class _LiveWebcamProcessor:
    """Thread-safe stateful webcam frame analyzer producing 4 tactical views + 6-zone forecasts."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._detector: BaseDetector | None = None
        self._masker = ForegroundMasker()
        self._flow_sensor = OpticalFlowSensor()
        self._heat_history: deque[np.ndarray] = deque(maxlen=20)
        self._prev_tracks: dict[int, tuple[float, float, float, float]] = {}
        self._zone_counts: dict[str, deque[tuple[int, float]]] = {}
        self._zone_speeds: dict[str, tuple[float, float]] = {}
        self._frame_count = 0

    def _ensure_detector(self) -> BaseDetector:
        if self._detector is None:
            for model_name in ("yolov8s.pt", "yolov8n.pt"):
                try:
                    det = _YoloPredictTracker(
                        model_name=model_name, conf=0.20, imgsz=640, tiled=False
                    )
                    det._ensure_model()
                    self._detector = det
                    break
                except Exception:
                    continue
            if self._detector is None:
                self._detector = OpenCVHOGDetector()
        return self._detector

    def reset(self) -> None:
        with self._lock:
            if self._detector is not None:
                self._detector.reset()
            self._masker.reset()
            self._flow_sensor.reset()
            self._heat_history.clear()
            self._prev_tracks.clear()
            self._zone_counts.clear()
            self._zone_speeds.clear()
            self._frame_count = 0

    @staticmethod
    def _draw_hud(
        canvas: np.ndarray,
        title: str,
        accent_bgr: tuple[int, int, int],
        zones_colors: list[tuple[str, tuple[int, int, int]]],
        total_people: int,
    ) -> np.ndarray:
        out = canvas.copy()
        h, w = out.shape[:2]
        bar = out.copy()
        cv2.rectangle(bar, (0, 0), (w, 32), (10, 16, 30), -1)
        out = cv2.addWeighted(bar, 0.85, out, 0.15, 0)
        cv2.putText(
            out,
            f"{title}  |  People: {total_people}",
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            accent_bgr,
            1,
            cv2.LINE_AA,
        )
        for zone, (_, bgr) in zip(SURGESENSE_ZONES, zones_colors):
            poly = zone.to_pixel_polygon(w, h)
            cv2.polylines(out, [poly], isClosed=True, color=bgr, thickness=2)
            x0 = int(min(poly[:, 0])) + 6
            y0 = max(36, int(min(poly[:, 1])) + 6)
            tag = f"{zone.name} {zone.subtitle}"
            tw = min(185, len(tag) * 6 + 14)
            cv2.rectangle(out, (x0, y0), (x0 + tw, y0 + 18), (10, 16, 30), -1)
            cv2.putText(
                out,
                tag,
                (x0 + 4, y0 + 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (235, 245, 255),
                1,
                cv2.LINE_AA,
            )
        return out

    def process_frame(
        self, image_b64: str, feed: str = "cctv", mirror: bool = True
    ) -> dict:
        if not image_b64:
            raise ValueError("Empty image payload.")
        raw_b64 = image_b64.split(",", 1)[1] if "," in image_b64 else image_b64
        buf = np.frombuffer(base64.b64decode(raw_b64), dtype=np.uint8)
        frame_raw = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame_raw is None:
            raise ValueError("Invalid JPEG/PNG frame bytes.")

        with self._lock:
            self._frame_count += 1
            ts = time.monotonic()
            frame_bgr = VideoVisionProcessor.resize_frame(frame_raw, max_proc_width=640)
            if mirror:
                frame_bgr = cv2.flip(frame_bgr, 1)
            h, w = frame_bgr.shape[:2]

            detector = self._ensure_detector()
            dets = detector.detect_and_track(frame_bgr)

            bw_mask = self._masker.apply(frame_bgr)
            if dets:
                det_mask = np.zeros((h, w), dtype=np.uint8)
                for d in dets:
                    x1, y1, x2, y2 = d.bbox
                    cx, cy = int(round((x1 + x2) / 2.0)), int(round((y1 + y2) / 2.0))
                    rx, ry = max(2, int(round((x2 - x1) * 0.42))), max(2, int(round((y2 - y1) * 0.46)))
                    cv2.ellipse(det_mask, (cx, cy), (rx, ry), 0, 0, 360, 255, -1)
                bw_mask = cv2.bitwise_or(bw_mask, det_mask)

            flow_mag, flow_ang, flow_vis_rgb = self._flow_sensor.compute(frame_bgr)

            small_fg = (
                cv2.resize(bw_mask, (128, 72), interpolation=cv2.INTER_AREA).astype(np.float32)
                / 255.0
            )
            self._heat_history.append(small_fg)
            heat_grid = cv2.GaussianBlur(np.sum(self._heat_history, axis=0), (5, 5), 1.2)
            max_h = max(float(np.max(heat_grid)), 1e-5)
            heat_u8 = np.clip((heat_grid / max_h) * 255.0, 0, 255).astype(np.uint8)
            heat_bgr = cv2.applyColorMap(
                cv2.resize(heat_u8, (w, h), interpolation=cv2.INTER_CUBIC),
                cv2.COLORMAP_INFERNO,
            )

            # Track kinematics (60 px/m nominal indoor scale)
            kin_map: dict[int, tuple[float, float, float]] = {}
            for d in dets:
                xc, yc = _floor_anchor(d)
                prev = self._prev_tracks.get(d.track_id)
                if prev is not None and ts > prev[3]:
                    dt = ts - prev[3]
                    vx = (xc - prev[0]) / 60.0 / dt
                    vy = (yc - prev[1]) / 60.0 / dt
                    spd = math.hypot(vx, vy)
                else:
                    vx, vy, spd = 0.0, 0.0, 0.0
                self._prev_tracks[d.track_id] = (xc, yc, spd, ts)
                kin_map[d.track_id] = (vx, vy, spd)

            sys_obj, _ = _STATE.ensure_ready("conservative")
            drafts: list[dict] = []
            snap_zones: list[dict] = []

            for zone in SURGESENSE_ZONES:
                poly_px = zone.to_pixel_polygon(w, h)
                z_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(z_mask, [poly_px], 255)
                z_area_px = max(int(np.count_nonzero(z_mask)), 1)
                in_z = cv2.bitwise_and(bw_mask, z_mask)
                occ_pct = float(np.clip((np.count_nonzero(in_z) / z_area_px) * 110.0, 0.0, 99.0))

                z_dets = [
                    d for d in dets if cv2.pointPolygonTest(poly_px, _floor_anchor(d), False) >= 0
                ]
                pax = len(z_dets)
                density = round(pax / max(zone.area_m2, 1e-6), 4)

                cq = self._zone_counts.setdefault(zone.zone_id, deque(maxlen=10))
                if cq and ts > cq[0][1]:
                    growth_rate = (pax - cq[0][0]) / (ts - cq[0][1])
                else:
                    growth_rate = 0.0
                cq.append((pax, ts))

                active_px = in_z > 0
                if np.any(active_px):
                    flow_spd = float(np.mean(flow_mag[active_px])) * 0.25
                    angs = flow_ang[active_px]
                    coh = float(np.hypot(np.mean(np.cos(angs)), np.mean(np.sin(angs))))
                    flow_score = float(np.clip(1.0 - coh, 0.0, 1.0))
                    heading = degrees_to_heading(
                        math.degrees(math.atan2(float(np.mean(np.sin(angs))), float(np.mean(np.cos(angs))))),
                        flow_spd,
                    )
                else:
                    flow_spd, flow_score, heading = 0.0, 0.0, "Stationary"

                if z_dets:
                    avg_speed = float(np.mean([kin_map[d.track_id][2] for d in z_dets])) or flow_spd
                else:
                    avg_speed = flow_spd

                prev_spd = self._zone_speeds.get(zone.zone_id)
                accel = (avg_speed - prev_spd[0]) / max(ts - prev_spd[1], 0.05) if prev_spd else 0.0
                self._zone_speeds[zone.zone_id] = (avg_speed, ts)

                bottleneck = float(np.clip((occ_pct / 100.0) * (1.0 - min(avg_speed, 1.5) / 1.5), 0.0, 1.0))
                hist_choke = round(bottleneck * 100.0, 1)

                curr_cr, curr_rf, _, curr_final, curr_prob = sys_obj._evaluate_point(
                    zone=zone,
                    people_count=pax,
                    density=density,
                    growth_rate=growth_rate,
                    speed=avg_speed,
                    flow_score=flow_score,
                    acceleration=accel,
                    bottleneck=bottleneck,
                    hist_choke_pct=hist_choke,
                )

                tau = 3.0
                rate_per_min = float(np.clip(growth_rate * 60.0 / max(zone.area_m2, 1.0), -0.30, 0.40))
                horizons: list[HorizonForecast] = []
                for h_lbl, h_min in DEFAULT_HORIZONS:
                    t_eff = tau * (1.0 - math.exp(-h_min / tau))
                    p_dens = float(np.clip(density + rate_per_min * t_eff, 0.05, 3.50))
                    delta_d = p_dens - density
                    p_occ = float(np.clip(occ_pct + (delta_d / 2.2) * 100.0, 0.0, 100.0))
                    p_spd = float(np.clip(avg_speed * max(0.20, 1.0 - 0.25 * max(delta_d, 0.0)), 0.12, 3.5))
                    p_bnk = float(np.clip(bottleneck + 0.20 * max(delta_d, 0.0) - 0.10 * max(-delta_d, 0.0), 0.0, 1.0))
                    h_cr, h_rf, h_probs, h_final, h_prob = sys_obj._evaluate_point(
                        zone=zone,
                        people_count=int(round(p_dens * zone.area_m2)),
                        density=p_dens,
                        growth_rate=float(np.clip(growth_rate * math.exp(-h_min / tau), -3.0, 4.0)),
                        speed=p_spd,
                        flow_score=flow_score,
                        acceleration=0.0,
                        bottleneck=p_bnk,
                        hist_choke_pct=hist_choke,
                    )
                    horizons.append(
                        HorizonForecast(
                            horizon_label=h_lbl,
                            horizon_min=h_min,
                            projected_density=round(p_dens, 3),
                            projected_occupancy_pct=round(p_occ, 1),
                            projected_speed=round(p_spd, 3),
                            projected_bottleneck=round(p_bnk, 3),
                            crowd_rise_score=round(float(h_cr.total_score), 1),
                            crowd_rise_category=h_cr.category.value,
                            rf_category=h_rf.value,
                            rf_probabilities=h_probs,
                            final_risk=h_final.value,
                            stampede_probability_pct=h_prob,
                        )
                    )

                ttc_min = sys_obj._compute_zone_ttc(
                    curr_density=density,
                    curr_cr_score=curr_cr.total_score,
                    curr_final=curr_final,
                    rate_per_min=rate_per_min,
                    horizons=horizons,
                )

                drafts.append(
                    {
                        "zone": zone,
                        "pax": pax,
                        "density": round(density, 3),
                        "occ_pct": round(occ_pct, 1),
                        "cr_score": round(float(curr_cr.total_score), 1),
                        "rf_cat": curr_rf.value,
                        "final_risk": curr_final.value,
                        "final_lvl": curr_final,
                        "prob_pct": curr_prob,
                        "rate_per_min": round(rate_per_min, 3),
                        "choke": hist_choke,
                        "ttc_min": ttc_min,
                        "bottleneck": bottleneck,
                        "horizons": horizons,
                    }
                )
                snap_zones.append(
                    {
                        "zone_id": zone.zone_id,
                        "avg_speed_mps": round(avg_speed, 2),
                        "movement_heading": heading,
                    }
                )

            zones_out: list[dict] = []
            for d in drafts:
                z = d["zone"]
                others = [o for o in drafts if o["zone"].zone_id != z.zone_id]
                safest = min(others, key=lambda o: (o["prob_pct"], o["density"])) if others else d
                safest_lbl = f"{safest['zone'].name} ({safest['zone'].subtitle})"
                guard = generate_guard_directive(
                    zone_name=f"{z.name} ({z.subtitle})",
                    final_risk=d["final_lvl"],
                    people_count=d["pax"],
                    occupancy_pct=d["occ_pct"],
                    bottleneck=d["bottleneck"] >= 0.25,
                    safest_zone_name=safest_lbl,
                )
                maint = _build_maintenance_recommendation(
                    zone=z,
                    curr_density=d["density"],
                    horizon_5m=d["horizons"][-1],
                    hist_choke_pct=d["choke"],
                )
                zones_out.append(
                    {
                        "zone_id": z.zone_id,
                        "zone_name": z.zone_name if hasattr(z, "zone_name") else z.name,
                        "subtitle": z.subtitle,
                        "current_people": d["pax"],
                        "current_density": d["density"],
                        "current_occupancy_pct": d["occ_pct"],
                        "current_crowd_rise": d["cr_score"],
                        "current_rf_risk": d["rf_cat"],
                        "current_final_risk": d["final_risk"],
                        "current_stampede_prob_pct": d["prob_pct"],
                        "density_trend_per_min": d["rate_per_min"],
                        "historical_choke_score_pct": d["choke"],
                        "estimated_ttc_min": d["ttc_min"],
                        "horizons": [asdict(hf) for hf in d["horizons"]],
                        "guard_action": guard,
                        "maintenance_recommendation": maint,
                    }
                )

            alerts = [
                zo["guard_action"]
                for zo in sorted(zones_out, key=lambda x: x["current_stampede_prob_pct"], reverse=True)
                if RiskLevel(zo["current_final_risk"]).severity >= RiskLevel.HIGH.severity
                or zo["current_stampede_prob_pct"] >= 50.0
            ] or ["All camera zones clear; routine patrol active."]
            maint_plan = list(dict.fromkeys(zo["maintenance_recommendation"] for zo in zones_out))

            # Render requested tactical view
            zone_colors = [(d["zone"].zone_id, d["final_lvl"].color_bgr) for d in drafts]
            if feed == "heatmap":
                canvas = cv2.addWeighted(frame_bgr, 0.48, heat_bgr, 0.52, 0)
                canvas = self._draw_hud(
                    canvas,
                    "LIVE CAMERA · THERMAL HEATMAP",
                    (110, 200, 255),
                    [(zid, (40, 155, 255)) for zid, _ in zone_colors],
                    len(dets),
                )
            elif feed == "mask":
                canvas = cv2.cvtColor(bw_mask, cv2.COLOR_GRAY2BGR)
                canvas = self._draw_hud(
                    canvas,
                    "LIVE CAMERA · FOREGROUND MASK",
                    (248, 189, 56),
                    [(zid, (248, 189, 56)) for zid, _ in zone_colors],
                    len(dets),
                )
            elif feed == "flow":
                flow_bgr = cv2.cvtColor(flow_vis_rgb, cv2.COLOR_RGB2BGR)
                canvas = cv2.addWeighted(frame_bgr, 0.24, flow_bgr, 0.76, 0)
                canvas = self._draw_hud(
                    canvas,
                    "LIVE CAMERA · OPTICAL FLOW",
                    (128, 222, 74),
                    [(zid, (128, 222, 74)) for zid, _ in zone_colors],
                    len(dets),
                )
            else:
                canvas = frame_bgr.copy()
                for d in drafts:
                    poly = d["zone"].to_pixel_polygon(w, h)
                    overlay = canvas.copy()
                    cv2.fillPoly(overlay, [poly], d["final_lvl"].color_bgr)
                    canvas = cv2.addWeighted(overlay, 0.14, canvas, 0.86, 0)
                for det in dets:
                    x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
                    draw_corner_box(canvas, x1, y1, x2, y2)
                    lbl_txt = f"#{det.track_id} {int(round(det.confidence * 100))}%"
                    cv2.rectangle(
                        canvas,
                        (x1, max(y1 - 15, 0)),
                        (x1 + len(lbl_txt) * 7 + 4, max(y1, 15)),
                        (12, 18, 30),
                        -1,
                    )
                    cv2.putText(
                        canvas,
                        lbl_txt,
                        (x1 + 2, max(y1 - 4, 11)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.36,
                        (255, 248, 225),
                        1,
                        cv2.LINE_AA,
                    )
                canvas = self._draw_hud(
                    canvas,
                    "LIVE CAMERA · YOLOv8s + SURGESENSE AI",
                    (56, 189, 248),
                    zone_colors,
                    len(dets),
                )

            ok, encoded = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if not ok:
                raise RuntimeError("Failed to encode annotated live camera frame.")
            out_b64 = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")

            ttcs = [zo["estimated_ttc_min"] for zo in zones_out if zo["estimated_ttc_min"] is not None]
            return {
                "status": "ok",
                "image_b64": out_b64,
                "total_people": len(dets),
                "report": {
                    "source": "Live Laptop Camera",
                    "frames_evaluated": self._frame_count,
                    "overall_stampede_prob_pct": max(zo["current_stampede_prob_pct"] for zo in zones_out),
                    "earliest_ttc_min": min(ttcs) if ttcs else None,
                    "zones": zones_out,
                    "immediate_alerts": alerts,
                    "maintenance_plan": maint_plan,
                },
                "latest_video_snapshot": {
                    "latest_frame": {
                        "total_people": len(dets),
                        "zones": snap_zones,
                    }
                },
            }


_LIVE_CAM = _LiveWebcamProcessor()


async def api_live_frame(request: Request) -> JSONResponse:
    try:
        payload = await request.json()
        image_b64 = str(payload.get("image_b64", ""))
        feed = str(payload.get("feed", "cctv"))
        mirror = bool(payload.get("mirror", True))
        result = await anyio.to_thread.run_sync(
            _LIVE_CAM.process_frame, image_b64, feed, mirror
        )
        return JSONResponse(result)
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    except Exception as exc:
        return JSONResponse({"error": f"Live frame processing failed: {exc}"}, status_code=500)


async def api_live_reset(request: Request) -> JSONResponse:
    await anyio.to_thread.run_sync(_LIVE_CAM.reset)
    return JSONResponse({"status": "reset"})


routes = [
    Route("/api/health", api_health, methods=["GET"]),
    Route("/api/dashboard-data", api_dashboard_data, methods=["GET"]),
    Route("/api/rf-predict", api_rf_predict, methods=["POST"]),
    Route("/api/analyze-video", api_analyze_video, methods=["POST"]),
    Route("/api/live-frame", api_live_frame, methods=["POST"]),
    Route("/api/live-reset", api_live_reset, methods=["POST"]),
    Mount("/", app=StaticFiles(directory=str(DOCS_DIR), html=True), name="static"),
]

middleware = [
    Middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
        allow_private_network=True,
    ),
]

@asynccontextmanager
async def _lifespan(_app: Starlette):
    """Pre-train & cache the conservative Random Forest engine so /api/health responds in <10ms."""
    await anyio.to_thread.run_sync(_STATE.ensure_ready, "conservative")
    yield


app = Starlette(routes=routes, middleware=middleware, lifespan=_lifespan)
