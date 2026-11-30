# CrowdPulse — Real-Time Crowd Risk Monitoring & Stampede Prevention System

> **Powered by SurgeSense AI** • Computer Vision, Multi-Zone Crowd Analytics, Historical Bottleneck Profiling, and Machine-Learning Risk Prediction.

---

## 1. Project Overview

**CrowdPulse** is an AI-driven security monitoring application designed for event venues, transit hubs, stadiums, and public gatherings. Rather than relying solely on simple head-counting (which degrades under heavy occlusion), CrowdPulse combines **six-zone perspective computer vision**, **static-retaining foreground masking**, **dense optical flow**, **thermal congestion heatmaps**, and **historical camera memory** to warn security personnel *before* dangerous crowd crushes or stampedes develop.

All extracted zone metrics feed into **SurgeSense AI**, our hybrid risk prediction engine combining interpretable rule-based scoring (**CROWD-RISE**) with a trained **Random Forest** machine-learning classifier (`99.58%` test accuracy).

---

## 2. Repository Branch Architecture

To maintain a clean separation of concerns between AI/vision research and frontend operator visualization, this repository is organized across dedicated branches:

| Branch | Responsibility | Key Modules |
| :--- | :--- | :--- |
| `main` | Integrated production release combining SurgeSense AI + CrowdPulse UI + automated tests | Full project suite |
| `surgesense-ai` | Computer vision sensors, mathematical crowd formulas, CROWD-RISE scoring, Random Forest ML training & dataset | `src/crowdpulse/vision.py`, `analytics.py`, `crowd_rise.py`, `rf_model.py`, `scripts/train_model.py` |
| `dashboard-ui` | Live streaming Streamlit operator console, dark command-center theme, and interactive UI prototype | `app.py`, `.streamlit/config.toml`, `docs/dashboard_prototype.html` |

---

## 3. System Pipeline & Mathematical Foundations

### Phase 1: Six-Zone Perspective Vision (`src/crowdpulse/vision.py`)
1. **Perspective Polygon Zone Division & ROI Masking:** Divides any CCTV camera angle into 6 perspective zones (`Zone 1 Entrance` through `Zone 6 Exit`) while masking out non-walkable obstacles.
2. **Black-and-White Foreground Mask (`MOG2` + Static Retention):** Isolates crowd occupancy pixels (`255`) from floor background (`0`) with slow-decay retention so dense, stationary crowds remain visible.
3. **Dense Optical Flow (`Farneback`):** Measures pixel-level movement speed (`px/frame`) and directional disorder/turbulence inside occupied zones.
4. **Sliding-Window Thermal Heatmap & Historical Bottleneck Memory:** Accumulates live congestion pressure and compares it against chronic pinch points learned from past CCTV logs.

### Phase 2: SurgeSense AI Engine (`crowd_rise.py` & `rf_model.py`)
- **Crowd Density:** $D = \frac{N}{A}$
- **Crowd Growth Rate:** $G = \frac{N_t - N_{t-1}}{\Delta t}$
- **Movement Speed & Direction:** $S = \frac{\sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}}{\Delta t}, \quad \theta = \operatorname{atan2}(v_y, v_x)$
- **CROWD-RISE Prototype Score (`0–100`):**
  $$R = 0.40 O_s + 0.30 G_s + 0.20 M_s + 0.10 B_s$$
- **Random Forest Classifier:** Trained on `2,400` multi-regime crowd observations (`data/crowdpulse_dataset.csv`) across `density`, `growth_rate`, `speed`, `flow_score`, `acceleration`, and `bottleneck` to classify zones into `LOW`, `MODERATE`, `HIGH`, and `CRITICAL`.

---

## 4. Directory Structure

```text
CrowdPulse/
├── app.py                        # Live streaming Streamlit Command Center UI
├── requirements.txt              # Python dependencies
├── .streamlit/config.toml        # Dark command-center theme & server settings
├── docs/
│   └── dashboard_prototype.html  # Interactive standalone UI blueprint
├── data/
│   └── crowdpulse_dataset.csv    # Structured training dataset (2,400 samples)
├── models/
│   ├── crowdpulse_rf.joblib      # Trained Random Forest classifier
│   └── rf_metrics.json           # Evaluation metrics (99.58% test accuracy)
├── scripts/
│   └── train_model.py            # Dataset generator & Random Forest trainer
├── src/crowdpulse/
│   ├── config.py                 # Zone definitions, risk levels & constants
│   ├── vision.py                 # 6-zone perspective vision, B&W mask, optical flow & heatmap
│   ├── analytics.py              # Crowd density, growth, kinematics & bottleneck math
│   ├── crowd_rise.py             # CROWD-RISE rule-based scoring engine
│   ├── rf_model.py               # Random Forest training, inference & decision fusion
│   ├── heatmap.py                # Spatial grid heatmap generator
│   ├── detector.py               # YOLOv8 / OpenCV HOG detectors & crowd simulator
│   └── pipeline.py               # End-to-end frame orchestration pipeline
├── tests/
│   ├── test_crowdpulse.py        # Core analytics, CROWD-RISE & ML unit tests
│   └── test_vision.py            # Six-zone vision & historical memory tests
└── videos/                       # Drop local CCTV .mp4/.avi clips here for live streaming
```

---

## 5. Quick Start

### 1. Create Virtual Environment & Install Dependencies
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Train / Verify SurgeSense Random Forest Model
```powershell
.\.venv\Scripts\python.exe scripts\train_model.py
```

### 3. Launch Live CrowdPulse Dashboard
Drop any CCTV `.mp4` clip into `videos/` or `data/` (or use the built-in Live Webcam / Simulation modes) and run:
```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### 4. Run Automated Test Suite
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
