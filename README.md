# CrowdPulse — Real-Time Crowd Risk Monitoring & Stampede Prevention System

> **Powered by SurgeSense AI** • Six-Zone Perspective Computer Vision, Tiled YOLOv8s Human Detection, Hybrid CROWD-RISE + Random Forest Stampede Forecasting, Tactical Operator Dashboard, and Live Laptop Camera Inference.

- **Live Online Guard Monitor (GitHub Pages):** https://pranjal445588.github.io/CrowdPulse/
- **GitHub Repository:** https://github.com/pranjal445588/CrowdPulse

---

## 1. Project Overview

**CrowdPulse** is an AI-driven crowd safety and stampede early-warning platform designed for event venues, concourse halls, transit hubs, and high-density staircases. Rather than relying solely on naive headcounts (which degrade under heavy occlusion), CrowdPulse combines **six-zone perspective computer vision**, **batched 3x2 tiled `YOLOv8s` human detection**, **static-retaining foreground masking**, **dense optical flow**, **thermal congestion heatmaps**, and **hybrid machine-learning risk forecasting** so security personnel can deploy guards and clear pinch points *before* critical crushes develop.

---

## 2. Synchronized Repository Branches

All three branches in this repository are maintained in sync with the complete integrated system:

| Branch | Role |
| :--- | :--- |
| `main` | Integrated production release + GitHub Pages (`docs/`) deployment |
| `surgesense-ai` | Computer vision, tiled YOLOv8s detector, CROWD-RISE & Random Forest predictor modules |
| `dashboard-ui` | Starlette live API server (`server.py`), Tactical Web UI (`docs/`), and Streamlit console (`app.py`) |

---

## 3. System Architecture (4 Core Subsystems)

### Stage 1 — Six-Zone Perspective Vision (`src/crowdpulse/vision.py`)
1. **Perspective Polygon Zone Mapping:** Divides any angled CCTV frame into 6 calibrated spatial zones (`Zone 1 Upper-Left Hall` through `Zone 6 Right Staircase`) and computes lower-torso floor anchors for accurate zone assignment.
2. **Foreground Occupancy Mask (`MOG2` + Static Retention):** Separates people (`255`) from the walkable floor (`0`) while retaining slow-moving/standing crowds.
3. **Dense Optical Flow (`Farneback`):** Measures pixel-level crowd speed (`px/frame`), heading angle, flow disorder/turbulence, and bottleneck compression.
4. **Sliding-Window Thermal Heatmap & Bottleneck Memory:** Accumulates spatial pressure across frames and cross-references chronic pinch-point maps (`models/`).

### Stage 2 — Refined SurgeSense AI Human Detection (`src/crowdpulse/surgesense.py`, `surgesense_cli.py`)
- **Batched `3×2` Overlapping Tiles + Global Pass:** Combines a global `1280px` `YOLOv8s` inference pass with batched `3×2` overlapping tiles (`tile_imgsz=832`, `tile_conf=0.14`, `tile_overlap=0.22`) to recover small distant people in upper-hall concourses (`122.0` avg people/frame and `127` detections on frame #45 of sample 1080p atrium footage).
- **Geometric & Containment Filtering:** Removes clipped tile-seam artifacts, rejects non-human aspect ratios (pillars/doorframes/rails), and applies containment-aware NMS (`IoU > 0.45` and nested `IoMin > 0.78`).
- **Temporal Tracking & H.264 Encoding:** Uses global best-pair tracking with EMA box smoothing (`alpha=0.68`) + 1-frame occlusion coasting, and encodes 4 browser-playable H.264 MP4 streams via `imageio-ffmpeg` (`libx264`, `yuv420p`, `+faststart`).

### Stage 3 — Hybrid CROWD-RISE + Random Forest Predictor (`src/crowdpulse/predictor.py`, `surgesense_predict.py`)
- **Kinematics & CROWD-RISE Heuristic (`crowd_rise.py`, `analytics.py`):**
  $$R = 0.40 O_s + 0.30 G_s + 0.20 M_s + 0.10 B_s$$
- **Random Forest Classifier (`rf_model.py`, `predictor.py`):**
  - Core classifier (`models/crowdpulse_rf.joblib`): `99.58%` test accuracy across `2,400` balanced multi-regime observations (`480` test samples).
  - Video-calibrated predictor (`models/surgesense_predictor_rf.joblib`): `92.95% ± 5.08%` Stratified 5-Fold CV accuracy (`95.00%` holdout accuracy) on `96` extracted real CCTV zone rows (`+3` anchor samples).
- **Operational Forecasting:** Generates calibrated stampede probability (`%`), multi-horizon density & score forecasts (`+30s`, `+1m`, `+2m`, `+5m`), Time-to-Critical (`TTC`), Guard Deployment Plans, and Preventive Venue Maintenance directives (`LOW`, `MODERATE`, `HIGH`, `CRITICAL`).

### Stage 4 — Security-Guard Tactical Dashboard & Live Laptop Camera (`server.py`, `docs/`)
- **Streamlined Operator UI (`docs/index.html`, `docs/styles.css`, `docs/app.js`):** Focused on security operations across two views (**Live Monitor** and **Alerts & Dispatch**) with 6-zone status telemetry, guard directives, and preventive alerts.
- **4 Synchronized Tactical Feeds:** Switch between **Annotated CCTV**, **Thermal Heatmap**, **Foreground Mask**, and **Dense Optical Flow** (`docs/assets/surgesense_*_output.mp4`).
- **Given CCTV Video vs. Live Laptop Camera Mode:** Switch between pre-recorded tactical CCTV analysis and live webcam streaming powered by Starlette ASGI (`server.py` `/api/live-frame` running `YOLOv8s`, optical flow, heatmap, and RF inference) with an automatic in-browser fallback when opened statically on GitHub Pages.

---

## 4. Directory Structure

```text
CrowdPulse/
├── server.py                        # Starlette + Uvicorn REST & live-camera inference API
├── surgesense_cli.py                # CLI for 6-zone tiled YOLOv8s CCTV detection & 4 video exports
├── surgesense_predict.py            # CLI for multi-horizon stampede prediction & evaluation charts
├── app.py                           # Optional Streamlit monitoring console
├── requirements.txt                 # Complete Python runtime & test dependencies
├── docs/                            # GitHub Pages Tactical Web Dashboard
│   ├── index.html                   # 2-tab security guard UI + source switcher
│   ├── styles.css                   # High-contrast tactical dark theme
│   ├── app.js                       # Synchronized video player, webcam streamer & RF prediction client
│   └── assets/                      # Pre-rendered H.264 tactical videos & JSON prediction reports
├── src/crowdpulse/
│   ├── config.py                    # Zone configs, thresholds & risk levels
│   ├── analytics.py                 # Density, growth rate, speed, flow & bottleneck math
│   ├── crowd_rise.py                # Interpretable CROWD-RISE weighted risk engine
│   ├── rf_model.py                  # Core Random Forest classifier & conservative decision fusion
│   ├── surgesense.py                # Tiled YOLOv8s detector, tracker & 4-stream H.264 video exporter
│   ├── predictor.py                 # Multi-horizon stampede forecaster, CV evaluator & dispatch planner
│   ├── vision.py                    # 6-zone perspective mapping, MOG2 mask, Farneback flow & heatmaps
│   ├── heatmap.py                   # Spatial congestion grid generator
│   ├── detector.py                  # Base detector abstractions (YOLO / HOG / simulator)
│   └── pipeline.py                  # Frame processing pipeline
├── scripts/
│   └── train_model.py               # Synthetic/balanced RF dataset generator & trainer
├── models/                          # Serialized joblib RF models & JSON evaluation metrics
├── data/                            # CSV feature datasets, prediction JSON reports & PNG charts
└── tests/
    ├── test_crowdpulse.py           # Core math, CROWD-RISE & RF tests
    ├── test_vision.py               # Perspective 6-zone vision & memory tests
    ├── test_surgesense.py           # Tiled YOLO detection, NMS & zone pipeline tests
    ├── test_predictor.py            # Multi-horizon stampede predictor tests
    └── test_server.py               # Starlette API, CORS & live-frame endpoint tests
```

---

## 5. Quick Start (Windows PowerShell)

### 1. Set Up Virtual Environment & Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Launch Tactical Web Dashboard + Live Laptop Camera Backend
```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
```
Then open `http://127.0.0.1:8000/` (or use the online GitHub Pages dashboard at `https://pranjal445588.github.io/CrowdPulse/`, which automatically connects to `http://127.0.0.1:8000` when running locally for live webcam `YOLOv8s` inference).

### 3. Run Standalone SurgeSense CCTV Detection & Stampede Forecasting
```powershell
# Process a CCTV video into 4 synchronized tactical H.264 streams + zone CSV
.\.venv\Scripts\python.exe surgesense_cli.py --video path\to\cctv.mp4

# Run Random Forest training/CV and generate multi-horizon stampede forecasts
.\.venv\Scripts\python.exe surgesense_predict.py --source data\surgesense_video_features.csv
```

### 4. Run Streamlit Console (Optional Legacy UI)
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 5. Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Expected result: **21 passed** across `test_crowdpulse.py`, `test_vision.py`, `test_surgesense.py`, `test_predictor.py`, and `test_server.py`.
