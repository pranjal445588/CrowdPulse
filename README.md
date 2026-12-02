# CrowdPulse — Real-Time Crowd Risk Monitoring & Stampede Prevention System

> **Powered by SurgeSense AI** • Tiled YOLOv8s Crowd Detection, Six-Zone Perspective Computer Vision, Hybrid CROWD-RISE + Random Forest Multi-Horizon Stampede Prediction, and a Tactical Security-Guard Web Console.

**Live Online Dashboard (GitHub Pages):** [https://pranjal445588.github.io/CrowdPulse/](https://pranjal445588.github.io/CrowdPulse/)  
**GitHub Repository:** [https://github.com/pranjal445588/CrowdPulse](https://github.com/pranjal445588/CrowdPulse)

---

## 1. Project Overview

**CrowdPulse** is an end-to-end AI CCTV crowd risk monitoring and early stampede-warning system designed for transit hubs, event venues, stadiums, and crowded public concourses. Rather than relying solely on raw head counts, CrowdPulse fuses **high-recall tiled human detection**, **six-zone perspective geometry**, **static-retaining foreground masking**, **dense optical flow**, **thermal congestion heatmaps**, and **Random Forest multi-horizon forecasting** into a focused security-guard command console with **Given CCTV Video** and **Live Laptop Camera** modes.

---

## 2. System Architecture (4 Integrated Stages)

### Stage 1: Six-Zone Perspective Vision (`src/crowdpulse/vision.py`, `src/crowdpulse/config.py`)
- **Perspective Polygon Zone Division & ROI Masking:** Splits camera frames into 6 perspective zones (`Zone 1 Entrance` through `Zone 6 Exit` / `Main Hall`–`Side Passage`) calibrated to camera depth while ignoring non-walkable walls/railings.
- **Static-Retaining Foreground Mask (`ForegroundMasker`):** Uses `MOG2` background subtraction combined with slow-decay static retention so dense, stalled crowds remain visible rather than fading into the background.
- **Dense Optical Flow (`OpticalFlowSensor`):** Computes `Farneback` pixel velocity (`px/frame`) and directional disorder/turbulence inside occupied zones.
- **Sliding-Window Thermal Heatmap & Historical Memory (`heatmap.py`):** Accumulates rolling congestion heatmaps and persists chronic bottleneck profiles per camera (`*.npz`).

### Stage 2: Refined SurgeSense AI Human Detection (`src/crowdpulse/surgesense.py`, `surgesense_cli.py`)
- **Batched `3×2` Overlapping Tiled Inference (`_YoloPredictTracker`):** Runs `YOLOv8s` on a full-frame `1280px` pass (`conf=0.18`) plus 6 batched overlapping `3×2` tiles (`tile_overlap=0.22`, `tile_imgsz=832`, `tile_conf=0.14`) to recover small distant people in far hall rows.
- **False-Positive & Duplicate Suppression:** Filters interior tile-seam clipped slivers, rejects implausible extreme aspect ratios (`_is_plausible_human_box`, e.g., thin doorframes or flat barriers), and applies containment-aware NMS (`IoU > 0.45` and nested torso-in-body `IoMin > 0.78`).
- **Temporal Tracking & Corner-Bracket HUD:** Global best-pair Hungarian-style track association with EMA box smoothing (`alpha=0.68`) and 1-frame occlusion coasting (`~124.9` avg detections/frame on dense 1080p atrium CCTV).
- **Synchronized Tactical Outputs:** Exports 4 aligned browser-ready H.264 feeds (`libx264`, `yuv420p`, `+faststart`) via `imageio-ffmpeg` (`Annotated CCTV`, `Thermal Heatmap`, `Foreground Mask`, `Optical Flow`).

### Stage 3: Hybrid CROWD-RISE + Random Forest Stampede Predictor (`src/crowdpulse/crowd_rise.py`, `rf_model.py`, `predictor.py`, `surgesense_predict.py`)
- **Crowd Kinematics & CROWD-RISE Scoring:**
  $$D = \frac{N}{A}, \qquad G = \frac{N_t - N_{t-1}}{\Delta t}, \qquad R = 0.40 O_s + 0.30 G_s + 0.20 M_s + 0.10 B_s$$
- **Random Forest Multi-Horizon Risk Forecasting (`StampedePredictionSystem`):**
  - **Real-Data Validation (`models/surgesense_predictor_metrics.json`):** `92.95% ± 5.08%` Stratified 5-Fold CV accuracy (`95.00%` holdout accuracy) on extracted 6-zone CCTV observations, plus `99.58%` synthetic multi-regime accuracy (`models/rf_metrics.json`).
  - **Multi-Horizon Forecasting & Directives:** Projects damped trajectories across `+30s`, `+1m`, `+2m`, and `+5m`, computes calibrated stampede probability (`%`) and Time-to-Critical (`TTC`), and emits actionable **Guard Deployment** and **Preventive Venue Maintenance** directives.

### Stage 4: Tactical Guard Web Console & Live Camera API (`server.py`, `docs/`)
- **Streamlined Operator UI (`docs/index.html`, `docs/app.js`, `docs/styles.css`):** Focused 2-tab layout (`Live Monitor` and `Alerts & Dispatch`) built for rapid guard decision-making with **4 switchable synchronized feeds** (`Annotated CCTV`, `Thermal Heatmap`, `Foreground Mask`, `Optical Flow`), interactive 6-zone overlays, and real-time zone risk cards.
- **Dual Video & Live Laptop Camera Mode:** Toggle between **Given CCTV Video** and **Live Laptop Camera** (`getUserMedia` with device selector, `Mirror` toggle, and Start/Stop controls). Uses `/api/live-frame` (`YOLOv8s` + server heat/mask/flow) when the local backend is online, with an automatic in-browser pixel-vision fallback on GitHub Pages.
- **Starlette + Uvicorn Backend (`server.py`):** Pre-warms the Random Forest predictor during ASGI `_lifespan` and serves `/api/health`, `/api/dashboard-data`, `/api/rf-predict`, `/api/analyze-video`, `/api/live-frame`, and `/api/live-reset` with Private Network Access CORS enabled.

---

## 3. Repository Branch Structure

All three repository branches (`main`, `surgesense-ai`, and `dashboard-ui`) are synchronized at the latest integrated release:

| Branch | Original Development Scope | Status |
| :--- | :--- | :--- |
| `main` | Integrated SurgeSense AI vision, Random Forest predictor, Starlette API, web dashboard & tests | **Up to date (Production & GitHub Pages)** |
| `surgesense-ai` | Computer vision sensors, tiled YOLOv8s detection, CROWD-RISE & Random Forest predictor | **Synced with `main`** |
| `dashboard-ui` | Tactical HTML/CSS/JS guard console, Live Camera mode & Streamlit command center | **Synced with `main`** |

---

## 4. Directory Structure

```text
CrowdPulse/
├── server.py                             # Starlette ASGI live API server & static host for docs/
├── surgesense_cli.py                     # Standalone SurgeSense AI video processor CLI
├── surgesense_predict.py                 # Multi-horizon Random Forest stampede predictor CLI
├── app.py                                # Streamlit 6-zone operator console
├── requirements.txt                      # Complete Python runtime & test dependencies
├── .streamlit/config.toml                # Streamlit dark theme & server config
├── docs/                                 # Static Tactical Web Dashboard (GitHub Pages root)
│   ├── index.html                        # 2-tab Guard Monitor & Alerts UI
│   ├── styles.css                        # Dark command-center stylesheet
│   ├── app.js                            # Feed switcher, Live Laptop Camera & API client
│   └── assets/
│       ├── surgesense_annotated_output.mp4
│       ├── surgesense_heatmap_output.mp4
│       ├── surgesense_mask_output.mp4
│       ├── surgesense_flow_output.mp4
│       ├── surgesense_forecast_report.json
│       └── surgesense_predictions.json
├── src/crowdpulse/
│   ├── config.py                         # Zones, thresholds, risk colors & paths
│   ├── surgesense.py                     # Tiled YOLOv8s tracker, HUD & SurgeSense AI pipeline
│   ├── predictor.py                      # Hybrid CROWD-RISE + RF multi-horizon stampede predictor
│   ├── vision.py                         # Perspective polygons, MOG2 mask, Farneback flow & memory
│   ├── analytics.py                      # Density, growth, speed, heading & bottleneck math
│   ├── crowd_rise.py                     # CROWD-RISE scoring engine
│   ├── rf_model.py                       # Random Forest classifier & decision fusion policies
│   ├── heatmap.py                        # Spatial thermal congestion grid
│   ├── detector.py                       # Detector interfaces, OpenCV HOG & crowd simulator
│   └── pipeline.py                       # End-to-end orchestration pipeline
├── scripts/
│   └── train_model.py                    # Synthetic training dataset & base RF model builder
├── data/                                 # Feature logs, evaluation plots & forecast reports
├── models/                               # Serialized .joblib Random Forest bundles & metrics
└── tests/                                # 21 automated tests covering core, vision, AI & server
    ├── test_crowdpulse.py
    ├── test_vision.py
    ├── test_surgesense.py
    ├── test_predictor.py
    └── test_server.py
```

---

## 5. Quick Start (Windows PowerShell)

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Launch the Live Tactical Web Dashboard + Live Laptop Camera API
```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000/` in your browser (or visit [https://pranjal445588.github.io/CrowdPulse/](https://pranjal445588.github.io/CrowdPulse/) while the local backend runs for live webcam `YOLOv8s` inference).

### 3. Run Standalone SurgeSense AI Video Analysis & Multi-Horizon Forecasting
```powershell
# Process any local CCTV clip into synchronized feeds & CSV metrics
.\.venv\Scripts\python.exe surgesense_cli.py --video data\your_cctv_clip.mp4

# Run Random Forest stampede probability & +30s..+5m zone forecasting
.\.venv\Scripts\python.exe surgesense_predict.py
```

### 4. Launch Alternative Streamlit Console (Optional)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 5. Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
All **21 automated tests** verify analytics math, CROWD-RISE scoring, 6-zone perspective vision, tiled detection/tracking, multi-horizon Random Forest forecasting, and Starlette API endpoints.
