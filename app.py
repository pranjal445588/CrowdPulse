"""CrowdPulse Streamlit App: Live CCTV + YOLOv8 Tracking + Six-Zone Vision Sensors."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from crowdpulse.analytics import Detection
from crowdpulse.detector import (
    BaseDetector,
    OpenCVHOGDetector,
    SyntheticCrowdSimulator,
    UltralyticsDetector,
)
from crowdpulse.rf_model import RiskPredictor, train_random_forest
from crowdpulse.vision import VideoVisionProcessor, VisionFrameOutput

st.set_page_config(
    page_title="CrowdPulse | Live Crowd Risk Monitoring",
    page_icon=":material/vital_signs:",
    layout="wide",
)


@st.cache_resource(max_entries=1)
def _get_rf_predictor() -> RiskPredictor:
    return RiskPredictor()


@st.cache_resource(max_entries=1)
def _get_yolo_detector() -> UltralyticsDetector | None:
    try:
        import ultralytics  # noqa: F401

        return UltralyticsDetector(model_name="yolov8n.pt", conf=0.20, imgsz=640)
    except Exception:
        return None


@st.cache_resource(max_entries=1)
def _get_hog_detector() -> OpenCVHOGDetector:
    return OpenCVHOGDetector()


def _discover_local_videos() -> list[Path]:
    """Scan local videos/ & data/ folders and D:\\CrowdPulse\\videos & data for CCTV clips."""
    app_root = Path(__file__).resolve().parent
    search_dirs = [
        app_root / "videos",
        app_root / "data",
        Path("D:/CrowdPulse/videos"),
        Path("D:/CrowdPulse/data"),
        Path("D:/CrowdPulse"),
    ]
    exts = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
    found: list[Path] = []
    seen: set[str] = set()
    for d in search_dirs:
        if d.exists() and d.is_dir():
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in exts:
                    key = str(p.resolve()).lower()
                    if key not in seen:
                        seen.add(key)
                        found.append(p)
    return found


def _risk_badge_text(risk_str: str) -> str:
    mapping = {
        "LOW": "🟢 LOW",
        "MODERATE": "🟡 MODERATE",
        "HIGH": "🟠 HIGH",
        "CRITICAL": "🔴 CRITICAL",
    }
    return mapping.get(risk_str, risk_str)


def _classify_zone_occ(occ: float, bottleneck: bool) -> str:
    if occ >= 80 or (occ >= 70 and bottleneck):
        return "CRITICAL"
    if occ >= 60:
        return "HIGH"
    if occ >= 35:
        return "MODERATE"
    return "LOW"


@dataclass
class _LiveStreamEngine:
    """Maintains persistent OpenCV capture, detector, and vision state across live ticks."""

    source_key: str = ""
    source_label: str = ""
    cap: cv2.VideoCapture | None = None
    sim: SyntheticCrowdSimulator | None = None
    vision_proc: VideoVisionProcessor = field(default_factory=VideoVisionProcessor)
    detector_mode: str = "YOLOv8n (Tracking)"
    detector: BaseDetector | None = None
    draw_detections: bool = True
    yolo_stride: int = 2
    step_counter: int = 0
    last_detections: list[Detection] = field(default_factory=list)
    fps: float = 30.0
    raw_frame_counter: int = 0
    history: deque[dict] = field(default_factory=lambda: deque(maxlen=360))
    last_vis: VisionFrameOutput | None = None
    error_msg: str | None = None

    def close(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def set_detector(
        self,
        mode: str,
        detector: BaseDetector | None,
        draw_detections: bool = True,
    ) -> None:
        self.draw_detections = draw_detections
        if mode != self.detector_mode or detector is not self.detector:
            self.detector_mode = mode
            self.detector = detector
            self.last_detections = []
            if self.detector is not None:
                self.detector.reset()

    def configure_video(self, path: Path, source_key: str) -> None:
        if self.source_key == source_key and self.cap is not None and self.cap.isOpened():
            return
        self.close()
        self.sim = None
        self.source_key = source_key
        self.source_label = path.name
        self.vision_proc = VideoVisionProcessor()
        self.history.clear()
        self.raw_frame_counter = 0
        self.step_counter = 0
        self.last_detections = []
        self.error_msg = None
        if self.detector is not None:
            self.detector.reset()

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            self.error_msg = f"Could not open video file: {path}"
            return
        self.cap = cap
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        # Warm up 4 frames so MOG2, optical flow, and detector start live immediately
        for _ in range(4):
            self.step(stride=2)

    def configure_webcam(self, cam_index: int = 0) -> None:
        key = f"webcam:{cam_index}"
        if self.source_key == key and self.cap is not None and self.cap.isOpened():
            return
        self.close()
        self.sim = None
        self.source_key = key
        self.source_label = f"Live Webcam #{cam_index}"
        self.vision_proc = VideoVisionProcessor()
        self.history.clear()
        self.raw_frame_counter = 0
        self.step_counter = 0
        self.last_detections = []
        self.error_msg = None
        if self.detector is not None:
            self.detector.reset()

        cap = cv2.VideoCapture(cam_index)
        if not cap.isOpened():
            self.error_msg = "No local webcam detected or camera is in use by another app."
            return
        self.cap = cap
        self.fps = 25.0
        for _ in range(3):
            self.step(stride=1)

    def configure_simulation(self, scenario: str) -> None:
        key = f"sim:{scenario}"
        if self.source_key == key and self.sim is not None:
            return
        self.close()
        self.source_key = key
        self.source_label = f"Live Simulation ({scenario})"
        self.sim = SyntheticCrowdSimulator(width=640, height=360, scenario=scenario, seed=42)
        self.vision_proc = VideoVisionProcessor()
        self.history.clear()
        self.raw_frame_counter = 0
        self.step_counter = 0
        self.last_detections = []
        self.error_msg = None

        bg = np.full((360, 640, 3), (32, 36, 42), dtype=np.uint8)
        for idx in range(3):
            self.vision_proc.process_frame(bg, timestamp=idx * 0.2, max_proc_width=640)
        for _ in range(4):
            self.step(stride=1)

    def step(self, stride: int = 3) -> VisionFrameOutput | None:
        if self.error_msg:
            return self.last_vis

        frame_bgr = None
        sim_dets: list[Detection] = []
        if self.sim is not None:
            frame_bgr, sim_dets = self.sim.step(dt=0.25)
            self.raw_frame_counter += 1
            ts = self.raw_frame_counter * 0.25
        elif self.cap is not None:
            if not self.source_key.startswith("webcam:"):
                for _ in range(max(0, stride - 1)):
                    if not self.cap.grab():
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        break
                    self.raw_frame_counter += 1

            ret, frame_bgr = self.cap.read()
            if not ret or frame_bgr is None:
                if not self.source_key.startswith("webcam:"):
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ret, frame_bgr = self.cap.read()
                if not ret or frame_bgr is None:
                    return self.last_vis

            self.raw_frame_counter += 1
            ts = self.raw_frame_counter / max(self.fps, 1.0)
        else:
            return self.last_vis

        self.step_counter += 1
        proc_frame = self.vision_proc.resize_frame(frame_bgr, max_proc_width=768)

        if self.sim is not None:
            dets = sim_dets
        elif self.detector is not None:
            if (self.step_counter - 1) % self.yolo_stride == 0 or not self.last_detections:
                self.last_detections = self.detector.detect_and_track(proc_frame)
            dets = self.last_detections
        else:
            dets = []

        vis = self.vision_proc.process_frame(
            proc_frame,
            timestamp=ts,
            update_historical_memory=True,
            max_proc_width=768,
            detections=dets,
            draw_detections=self.draw_detections,
        )
        self.last_vis = vis
        for z in vis.zones:
            self.history.append(
                {
                    "frame": vis.frame_index,
                    "zone": f"{z.name} ({z.subtitle})",
                    "occupancy_pct": z.occupancy_pct,
                    "speed_px": z.speed_px_per_frame,
                    "historical_match": z.historical_match_pct,
                }
            )
        return vis


if "stream_engine" not in st.session_state:
    st.session_state.stream_engine = _LiveStreamEngine()

engine: _LiveStreamEngine = st.session_state.stream_engine
initial_vids = _discover_local_videos()
yolo_det = _get_yolo_detector()

# Sidebar Live Controls
with st.sidebar:
    st.header(":material/tune: Live stream controls")
    is_live = st.toggle("Live streaming active", value=True, key="toggle_live_stream")
    stream_stride = st.slider(
        "Playback speed (frame step)",
        min_value=1,
        max_value=8,
        value=3,
        help="Higher frame step plays high-FPS CCTV footage faster on CPU.",
        key="live_stride",
    )

    detector_options = (
        ["YOLOv8n (Tracking)", "OpenCV HOG", "Mask + Flow Only"]
        if yolo_det is not None
        else ["OpenCV HOG", "Mask + Flow Only"]
    )
    det_mode = st.selectbox(
        "Human detector",
        options=detector_options,
        index=0,
        key="human_detector_mode",
    )
    show_boxes = st.toggle(
        "Show tracking bounding boxes",
        value=True,
        disabled=(det_mode == "Mask + Flow Only"),
        key="show_yolo_boxes",
    )
    active_detector: BaseDetector | None = (
        yolo_det
        if det_mode == "YOLOv8n (Tracking)"
        else (_get_hog_detector() if det_mode == "OpenCV HOG" else None)
    )
    engine.set_detector(det_mode, active_detector, draw_detections=show_boxes)

    default_src = "Local Videos" if initial_vids else "Simulation"
    input_mode = st.segmented_control(
        "Feed source",
        options=["Local Videos", "Live Webcam", "Simulation", "Upload CCTV"],
        default=default_src,
        key="feed_source_mode",
    )

    if input_mode == "Local Videos":
        local_vids = _discover_local_videos()
        if not local_vids:
            st.info(
                "Drop any .mp4 / .avi / .mov file into **videos/** or **data/** (or **D:\\CrowdPulse\\videos**) to stream it.",
                title="No local videos found",
            )
        else:
            chosen_vid = st.selectbox(
                "Active CCTV feed",
                options=local_vids,
                format_func=lambda p: f"{p.name} ({p.stat().st_size / (1024 * 1024):.1f} MB)",
                key="chosen_local_vid_live",
            )
            engine.configure_video(chosen_vid, source_key=f"video:{chosen_vid.resolve()}")

    elif input_mode == "Live Webcam":
        cam_idx = st.number_input("Camera index", min_value=0, max_value=4, value=0, step=1, key="cam_idx")
        engine.configure_webcam(int(cam_idx))

    elif input_mode == "Upload CCTV":
        uploaded = st.file_uploader(
            "Upload CCTV clip", type=["mp4", "avi", "mov", "mkv"], key="cctv_upload_live"
        )
        if uploaded is not None:
            up_key = f"upload:{uploaded.name}:{uploaded.size}"
            if st.session_state.get("uploaded_tmp_key") != up_key:
                old_tmp = st.session_state.get("uploaded_tmp_path")
                if old_tmp:
                    Path(old_tmp).unlink(missing_ok=True)
                with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
                    tmp.write(uploaded.read())
                    st.session_state.uploaded_tmp_path = tmp.name
                    st.session_state.uploaded_tmp_key = up_key
            engine.configure_video(Path(st.session_state.uploaded_tmp_path), source_key=up_key)
    else:
        scenario = st.selectbox(
            "Crowd scenario",
            options=["surge", "buildup", "normal"],
            format_func=lambda s: {
                "surge": "Bottleneck surge (High / Critical)",
                "buildup": "Gradual crowd buildup (Moderate / High)",
                "normal": "Normal concourse flow (Low)",
            }[s],
            key="sim_scenario_live",
        )
        engine.configure_simulation(scenario)

    zone_names_sidebar = [
        "Zone 1 - Entrance",
        "Zone 2 - Main Walkway",
        "Zone 3 - Open Area",
        "Zone 4 - Staircase",
        "Zone 5 - Gate",
        "Zone 6 - Exit",
    ]
    selected_zone_label = st.selectbox(
        "Inspect zone sensors & trends",
        options=zone_names_sidebar,
        index=3,
        key="sidebar_selected_zone",
    )
    selected_zone_idx = zone_names_sidebar.index(selected_zone_label)

st.title(":material/vital_signs: CrowdPulse — Real-time crowd risk monitoring")

run_interval = 0.35 if is_live else None


@st.fragment(run_every=run_interval)
def _live_monitoring_fragment() -> None:
    if engine.error_msg:
        st.error(engine.error_msg, title="Video stream unavailable")
        return

    vis_out = engine.step(stride=stream_stride) if is_live else engine.last_vis
    if vis_out is None:
        st.info("Waiting for video frames...", title="Initializing stream")
        return

    status_txt = "🟢 LIVE STREAMING" if is_live else "⏸ PAUSED"
    det_label = "Simulator" if engine.sim is not None else engine.detector_mode
    st.caption(
        f"{status_txt} • Source: **{engine.source_label}** • Detector: **{det_label}** • Frame #{vis_out.frame_index} ({vis_out.timestamp:.1f}s)"
    )

    peak_zone = max(vis_out.zones, key=lambda z: z.occupancy_pct)
    bottleneck_count = sum(1 for z in vis_out.zones if z.bottleneck_detected)
    overall_cat = _classify_zone_occ(peak_zone.occupancy_pct, peak_zone.bottleneck_detected)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        with st.container(border=True):
            st.metric("Overall risk status", _risk_badge_text(overall_cat))
    with k2:
        with st.container(border=True):
            st.metric(
                "Peak zone occupancy",
                f"{peak_zone.occupancy_pct:.1f}%",
                delta=peak_zone.name,
            )
    with k3:
        with st.container(border=True):
            st.metric("Bottleneck zones", f"{bottleneck_count} active")
    with k4:
        with st.container(border=True):
            st.metric("Tracked people (N)", f"{vis_out.total_people} pax")

    col_video, col_table = st.columns([7, 5])
    with col_video:
        with st.container(border=True):
            st.subheader(":material/videocam: Live camera footage (6-zone perspective)")
            st.image(
                vis_out.annotated_cctv_rgb,
                width="stretch",
                alt="Live six-zone perspective CCTV video stream",
            )

    with col_table:
        with st.container(border=True):
            st.subheader(":material/grid_view: Zone risk overview")
            zone_rows = [
                {
                    "Zone": f"{z.name} ({z.subtitle})",
                    "People (N)": z.people_count,
                    "Density (N/m²)": z.density,
                    "Occupancy": f"{z.occupancy_pct:.1f}%",
                    "Growth": f"{z.growth_pct_per_min:+.1f}%/min",
                    "Speed": f"{z.speed_px_per_frame:.2f}",
                    "Risk": _risk_badge_text(
                        _classify_zone_occ(z.occupancy_pct, z.bottleneck_detected)
                    ),
                }
                for z in vis_out.zones
            ]
            st.dataframe(
                pd.DataFrame(zone_rows),
                hide_index=True,
                alt="Live zone people count, density, occupancy, growth, speed, and risk table",
            )

    sel_z = vis_out.zones[selected_zone_idx]
    col_sel_metrics, col_sensors = st.columns([7, 5])

    with col_sel_metrics:
        with st.container(border=True):
            st.subheader(f":material/analytics: Real-time metrics ({sel_z.name} - {sel_z.subtitle})")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Occupancy", f"{sel_z.occupancy_pct:.1f}%")
            m2.metric("Growth (%/min)", f"{sel_z.growth_pct_per_min:+.1f}%")
            m3.metric("Speed (px/fr)", f"{sel_z.speed_px_per_frame:.2f}")
            m4.metric("Bottleneck", "Yes" if sel_z.bottleneck_detected else "No")

    with col_sensors:
        with st.container(border=True):
            st.subheader(f":material/sensors: Live sensors ({sel_z.name})")
            s1, s2, s3 = st.columns(3)
            with s1:
                st.image(
                    sel_z.heatmap_crop_rgb,
                    caption="Thermal heatmap",
                    width="stretch",
                    alt=f"Live thermal heatmap for {sel_z.name}",
                )
            with s2:
                st.image(
                    sel_z.bw_mask_crop_rgb,
                    caption="B&W mask",
                    width="stretch",
                    alt=f"Live black and white mask for {sel_z.name}",
                )
            with s3:
                st.image(
                    sel_z.flow_crop_rgb,
                    caption="Optical flow",
                    width="stretch",
                    alt=f"Live optical flow movement for {sel_z.name}",
                )

    if engine.history:
        df_h = pd.DataFrame(list(engine.history))
        sel_zone_full = f"{sel_z.name} ({sel_z.subtitle})"
        df_sel = df_h[df_h["zone"] == sel_zone_full].set_index("frame")
        if not df_sel.empty:
            c1, c2, c3 = st.columns(3)
            with c1:
                with st.container(border=True):
                    st.subheader(f"Occupancy trend ({sel_z.name})")
                    st.area_chart(
                        df_sel[["occupancy_pct"]],
                        color="#f43f5e",
                        alt=f"Live occupancy trend for {sel_z.name}",
                    )
            with c2:
                with st.container(border=True):
                    st.subheader(f"Movement trend ({sel_z.name})")
                    st.area_chart(
                        df_sel[["speed_px"]],
                        color="#38bdf8",
                        alt=f"Live movement trend for {sel_z.name}",
                    )
            with c3:
                with st.container(border=True):
                    st.subheader(f"Past choke match ({sel_z.name})")
                    st.area_chart(
                        df_sel[["historical_match"]],
                        color="#a855f7",
                        alt=f"Live historical bottleneck match for {sel_z.name}",
                    )


_live_monitoring_fragment()

with st.expander(":material/psychology: Baseline Random Forest model metrics (99.58% test accuracy)"):
    metrics = _get_rf_predictor().load_metrics()
    if metrics:
        mc1, mc2, mc3 = st.columns(3)
        mc1.metric("Test accuracy", f"{metrics['accuracy'] * 100:.2f}%")
        mc2.metric("Train samples", str(metrics["n_train"]))
        mc3.metric("Test samples", str(metrics["n_test"]))
        imp_df = pd.DataFrame(
            [{"Feature": k, "Importance": v} for k, v in metrics["feature_importances"].items()]
        ).set_index("Feature")
        st.bar_chart(imp_df, alt="Random Forest feature importances")
    if st.button(":material/refresh: Retrain Random Forest", key="btn_retrain_rf"):
        new_m = train_random_forest()
        st.success(
            f"Model retrained — test accuracy: {new_m['accuracy'] * 100:.2f}%",
            title="Training complete",
        )
