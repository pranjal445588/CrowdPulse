/* CrowdPulse Live Security Monitor Controller (Given CCTV Video + Live Laptop Camera) */
(() => {
  "use strict";

  const RISK_COLORS = {
    LOW: "#22c55e",
    MODERATE: "#eab308",
    HIGH: "#f97316",
    CRITICAL: "#ef4444",
  };
  const RISK_BGR_HEX = RISK_COLORS;
  const RISK_ORDER = { LOW: 0, MODERATE: 1, HIGH: 2, CRITICAL: 3 };
  const GAUGE_CIRC = 2 * Math.PI * 48; // ~301.59
  const HORIZON_LABELS = ["Now", "+30s", "+1m", "+2m", "+5m"];

  const TACTICAL_FEEDS = {
    cctv: {
      src: "assets/surgesense_annotated_output.mp4",
      caption: "Live Annotated CCTV · 6-Zone Tracking & Heading Vectors",
      camCaption: "Live Laptop Camera · 6-Zone Tracking & Detections",
    },
    heatmap: {
      src: "assets/surgesense_heatmap_output.mp4",
      caption: "Thermal Heatmap · High-Density Hotspot Intensity",
      camCaption: "Live Laptop Camera · Thermal Heatmap Intensity",
    },
    mask: {
      src: "assets/surgesense_mask_output.mp4",
      caption: "Foreground Mask · Crowd Silhouettes & Congestion Fill",
      camCaption: "Live Laptop Camera · Foreground Silhouette Mask",
    },
    flow: {
      src: "assets/surgesense_flow_output.mp4",
      caption: "Optical Flow · Movement Speed, Direction & Stall Zones",
      camCaption: "Live Laptop Camera · Directional Optical Flow",
    },
  };

  // Matches SURGESENSE_ZONES in src/crowdpulse/surgesense.py
  const PERSPECTIVE_ZONES = [
    {
      zone_id: "zone_1",
      zone_name: "Zone 1",
      subtitle: "Upper-Left Hall",
      area_m2: 20.0,
      poly: [[0.02, 0.10], [0.33, 0.10], [0.31, 0.49], [0.00, 0.49]],
    },
    {
      zone_id: "zone_2",
      zone_name: "Zone 2",
      subtitle: "Upper-Center Hall",
      area_m2: 20.0,
      poly: [[0.33, 0.10], [0.67, 0.10], [0.68, 0.49], [0.31, 0.49]],
    },
    {
      zone_id: "zone_3",
      zone_name: "Zone 3",
      subtitle: "Upper-Right Doors",
      area_m2: 20.0,
      poly: [[0.67, 0.10], [0.98, 0.10], [1.00, 0.49], [0.68, 0.49]],
    },
    {
      zone_id: "zone_4",
      zone_name: "Zone 4",
      subtitle: "Left Staircase",
      area_m2: 11.0,
      poly: [[0.00, 0.49], [0.31, 0.49], [0.36, 0.99], [0.00, 0.99]],
    },
    {
      zone_id: "zone_5",
      zone_name: "Zone 5",
      subtitle: "Center Staircase",
      area_m2: 11.0,
      poly: [[0.31, 0.49], [0.68, 0.49], [0.65, 0.99], [0.36, 0.99]],
    },
    {
      zone_id: "zone_6",
      zone_name: "Zone 6",
      subtitle: "Right Exit Lane",
      area_m2: 11.0,
      poly: [[0.68, 0.49], [1.00, 0.49], [1.00, 0.99], [0.65, 0.99]],
    },
  ];

  // Build 256-entry Inferno RGB LUT for client-side live Thermal Heatmap
  const INFERNO_LUT = (() => {
    const stops = [
      [0, 0, 4],
      [40, 11, 84],
      [101, 21, 110],
      [159, 42, 99],
      [212, 72, 66],
      [245, 125, 21],
      [250, 194, 40],
      [252, 255, 164],
    ];
    const lut = new Uint8ClampedArray(256 * 3);
    for (let i = 0; i < 256; i++) {
      const t = (i / 255) * (stops.length - 1);
      const idx = Math.min(stops.length - 2, Math.floor(t));
      const f = t - idx;
      lut[i * 3] = Math.round(stops[idx][0] + f * (stops[idx + 1][0] - stops[idx][0]));
      lut[i * 3 + 1] = Math.round(stops[idx][1] + f * (stops[idx + 1][1] - stops[idx][1]));
      lut[i * 3 + 2] = Math.round(stops[idx][2] + f * (stops[idx + 1][2] - stops[idx][2]));
    }
    return lut;
  })();

  const state = {
    apiBase: "",
    isLiveBackend: false,
    source: "recorded", // "recorded" | "webcam"
    activeFeed: "cctv", // "cctv" | "heatmap" | "mask" | "flow"
    mirrorCam: true,
    horizonIdx: 0,
    selectedZoneId: "zone_5",
    playTimer: null,
    report: null,
    snapshot: null,
    recordedReport: null,
    recordedSnapshot: null,
    opsLog: [],
    webcamStream: null,
    rafId: null,
    backendLoopActive: false,
    backendInFlight: false,
  };

  // Client-side vision buffers (160x90 processing grid)
  const PROC_W = 160;
  const PROC_H = 90;
  const camProc = {
    offCanvas: null,
    offCtx: null,
    apiCanvas: null,
    apiCtx: null,
    bgLuma: new Float32Array(PROC_W * PROC_H),
    prevLuma: new Float32Array(PROC_W * PROC_H),
    retention: new Float32Array(PROC_W * PROC_H),
    heatRing: [],
    heatAccum: new Float32Array(PROC_W * PROC_H),
    frameCount: 0,
    zoneMap: null,
    prevZoneOcc: {},
    lastMetricsUpdate: 0,
    lastResultImg: null,
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pointInPoly(px, py, polyNorm) {
    let inside = false;
    for (let i = 0, j = polyNorm.length - 1; i < polyNorm.length; j = i++) {
      const xi = polyNorm[i][0];
      const yi = polyNorm[i][1];
      const xj = polyNorm[j][0];
      const yj = polyNorm[j][1];
      const intersect = yi > py !== yj > py && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
      if (intersect) inside = !inside;
    }
    return inside;
  }

  function ensureZoneLookupMap() {
    if (camProc.zoneMap) return camProc.zoneMap;
    const map = new Int8Array(PROC_W * PROC_H);
    map.fill(-1);
    for (let y = 0; y < PROC_H; y++) {
      const ny = (y + 0.5) / PROC_H;
      for (let x = 0; x < PROC_W; x++) {
        const nx = (x + 0.5) / PROC_W;
        for (let zIdx = 0; zIdx < PERSPECTIVE_ZONES.length; zIdx++) {
          if (pointInPoly(nx, ny, PERSPECTIVE_ZONES[zIdx].poly)) {
            map[y * PROC_W + x] = zIdx;
            break;
          }
        }
      }
    }
    camProc.zoneMap = map;
    return map;
  }

  function resetClientVisionState() {
    camProc.bgLuma.fill(0);
    camProc.prevLuma.fill(0);
    camProc.retention.fill(0);
    camProc.heatRing = [];
    camProc.heatAccum.fill(0);
    camProc.frameCount = 0;
    camProc.prevZoneOcc = {};
    camProc.lastMetricsUpdate = 0;
    camProc.lastResultImg = null;
  }

  function getZoneSnapshotMap() {
    const map = {};
    const zones = state.snapshot?.latest_frame?.zones || [];
    zones.forEach((z) => {
      map[z.zone_id] = z;
    });
    return map;
  }

  function getZoneStateAtHorizon(zone, hIdx, snapMap) {
    const snapZ = snapMap[zone.zone_id];
    if (hIdx === 0) {
      return {
        label: "Now",
        density: zone.current_density,
        finalRisk: zone.current_final_risk,
        probPct: zone.current_stampede_prob_pct,
        speed: snapZ?.avg_speed_mps ?? 0.6,
        heading: snapZ?.movement_heading || "Stationary",
      };
    }
    const h = zone.horizons[hIdx - 1];
    return {
      label: h.horizon_label,
      density: h.projected_density,
      finalRisk: h.final_risk,
      probPct: h.stampede_probability_pct,
      speed: h.projected_speed,
      heading: snapZ?.movement_heading || "Projected",
    };
  }

  function renderMonitor() {
    const r = state.report;
    if (!r) return;
    const snapMap = getZoneSnapshotMap();

    document.querySelectorAll(".horizon-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.h) === state.horizonIdx);
    });
    $("horizonTagPill").textContent = `Horizon: ${HORIZON_LABELS[state.horizonIdx] || "Now"}`;

    let peakProb = 0;
    let peakRisk = "LOW";
    let worstZone = r.zones[0];
    let critCount = 0;
    let highCount = 0;
    let lowestProb = 999;
    let safestZone = r.zones[0];
    let nextWindowZone = null;
    let nextWindowMin = null;

    const computedZones = r.zones.map((z) => {
      const st = getZoneStateAtHorizon(z, state.horizonIdx, snapMap);
      if (st.probPct >= peakProb) {
        peakProb = st.probPct;
        worstZone = z;
      }
      if ((RISK_ORDER[st.finalRisk] ?? 0) > (RISK_ORDER[peakRisk] ?? 0)) {
        peakRisk = st.finalRisk;
      }
      if (st.finalRisk === "CRITICAL") critCount += 1;
      else if (st.finalRisk === "HIGH") highCount += 1;

      if (st.probPct < lowestProb) {
        lowestProb = st.probPct;
        safestZone = z;
      }
      if (z.estimated_ttc_min !== null && z.estimated_ttc_min !== undefined) {
        const t = Number(z.estimated_ttc_min);
        if (nextWindowMin === null || (nextWindowMin === 0 && t > 0) || (t > 0 && t < nextWindowMin)) {
          if (t === 0 && nextWindowMin === null) {
            nextWindowMin = 0;
            nextWindowZone = z;
          } else if (t > 0) {
            nextWindowMin = t;
            nextWindowZone = z;
          }
        }
      }
      return { zone: z, st };
    });

    const offset = GAUGE_CIRC * (1 - Math.min(100, Math.max(0, peakProb)) / 100);
    const gaugeCol = RISK_COLORS[peakRisk] || RISK_COLORS.CRITICAL;
    const arc = $("gaugeArc");
    arc.setAttribute("stroke-dashoffset", offset.toFixed(2));
    arc.setAttribute("stroke", gaugeCol);
    $("overallScoreText").textContent = `${peakProb.toFixed(1)}%`;
    $("overallScoreText").style.color = gaugeCol;

    const pill = $("overallRiskPill");
    pill.textContent = peakRisk;
    pill.className = `risk-pill risk-${peakRisk}`;

    $("overallAlertText").textContent =
      worstZone.guard_action ||
      r.immediate_alerts?.[0] ||
      "Maintain normal patrol across all venue zones.";

    const latestFrame = state.snapshot?.latest_frame;
    const totalPax = latestFrame
      ? latestFrame.total_people
      : r.zones.reduce((acc, z) => acc + z.current_people, 0);
    $("kpiTotalPax").textContent = `${totalPax} pax`;
    $("kpiAlertZones").textContent = `${critCount} Critical · ${highCount} High`;

    if (nextWindowZone) {
      $("kpiNextCritical").textContent =
        nextWindowMin === 0
          ? `Immediate (${nextWindowZone.zone_name})`
          : `${nextWindowMin.toFixed(2)} min (${nextWindowZone.zone_name})`;
    } else {
      $("kpiNextCritical").textContent = "Stable";
    }
    $("kpiReliefZone").textContent = `${safestZone.zone_name} · ${safestZone.subtitle}`;

    const grid = $("zoneGrid");
    grid.innerHTML = computedZones
      .map(({ zone, st }) => {
        const col = RISK_COLORS[st.finalRisk] || RISK_COLORS.MODERATE;
        const isSel = zone.zone_id === state.selectedZoneId;
        const ttcStr =
          zone.estimated_ttc_min !== null && zone.estimated_ttc_min !== undefined
            ? `${Number(zone.estimated_ttc_min).toFixed(2)}m`
            : "Stable";
        return `
          <button class="zone-card ${isSel ? "selected" : ""}" data-zone="${escapeHtml(zone.zone_id)}">
            <div class="zone-top">
              <span class="zone-name">${escapeHtml(zone.zone_name)} · ${escapeHtml(zone.subtitle)}</span>
              <span class="risk-pill risk-${escapeHtml(st.finalRisk)}">${escapeHtml(st.finalRisk)}</span>
            </div>
            <div class="zone-mid">
              <span class="zone-prob" style="color:${col};">${st.probPct.toFixed(1)}%</span>
              <span class="zone-meta">${st.density.toFixed(2)}/m² · ${ttcStr}</span>
            </div>
            <div class="progress-track">
              <div class="progress-fill" style="width:${Math.min(100, st.probPct)}%; background:${col};"></div>
            </div>
          </button>
        `;
      })
      .join("");

    grid.querySelectorAll(".zone-card").forEach((card) => {
      card.addEventListener("click", () => {
        state.selectedZoneId = card.dataset.zone;
        renderMonitor();
      });
    });

    const active =
      computedZones.find((item) => item.zone.zone_id === state.selectedZoneId) ||
      computedZones[0];
    const z = active.zone;
    const st = active.st;
    const zTtc =
      z.estimated_ttc_min !== null && z.estimated_ttc_min !== undefined
        ? `${Number(z.estimated_ttc_min).toFixed(2)} min`
        : "Stable";

    $("zoneDetailTitle").textContent = `${z.zone_name} (${z.subtitle}) — Horizon ${st.label}`;
    const dBadge = $("zoneDetailBadge");
    dBadge.textContent = st.finalRisk;
    dBadge.className = `risk-pill risk-${st.finalRisk}`;

    $("zdPax").textContent = `${z.current_people} pax`;
    $("zdDensity").textContent = `${st.density.toFixed(2)} /m²`;
    $("zdMovement").textContent = `${Number(st.speed).toFixed(2)} m/s (${st.heading})`;
    $("zdTtc").textContent = zTtc;
    $("zoneGuardText").textContent = z.guard_action;
    $("zoneMaintText").textContent = z.maintenance_recommendation;
  }

  function renderOpsTab() {
    const r = state.report;
    if (!r) return;

    const alerts = r.immediate_alerts || [];
    $("alertsQueueList").innerHTML = alerts
      .map(
        (txt, idx) => `
      <div class="ops-item">
        <div>${escapeHtml(txt)}</div>
        <button class="btn ack-btn" data-idx="${idx}">Dispatch</button>
      </div>
    `
      )
      .join("");

    $("alertsQueueList")
      .querySelectorAll(".ack-btn")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          btn.textContent = "Dispatched ✓";
          btn.disabled = true;
          logDispatch(alerts[Number(btn.dataset.idx)]);
        });
      });

    const maint = r.maintenance_plan || [];
    $("maintenanceList").innerHTML = maint
      .map(
        (m) => `
      <div class="ops-item">
        <span>${escapeHtml(m)}</span>
      </div>
    `
      )
      .join("");
  }

  function logDispatch(message) {
    const ts = new Date().toLocaleTimeString();
    state.opsLog.unshift(`[${ts}] Dispatched: ${message}`);
    $("opsLogList").innerHTML = state.opsLog
      .map((entry) => `<div style="margin-bottom:4px;">${escapeHtml(entry)}</div>`)
      .join("");
  }

  function updateMediaCaption() {
    const cfg = TACTICAL_FEEDS[state.activeFeed] || TACTICAL_FEEDS.cctv;
    $("mediaCaption").textContent = state.source === "webcam" ? cfg.camCaption : cfg.caption;
  }

  function switchVideoFeed(feedKey) {
    const cfg = TACTICAL_FEEDS[feedKey];
    if (!cfg) return;
    state.activeFeed = feedKey;
    document.querySelectorAll(".pill-btn[data-feed]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.feed === feedKey);
    });
    updateMediaCaption();

    if (state.source === "webcam") {
      return; // Live webcam loop reads state.activeFeed every frame
    }

    const vid = $("stageVideo");
    const prevTime = Number.isFinite(vid.currentTime) ? vid.currentTime : 0;
    const onMeta = () => {
      vid.removeEventListener("loadedmetadata", onMeta);
      if (prevTime > 0 && Number.isFinite(vid.duration) && vid.duration > 0) {
        vid.currentTime = prevTime % vid.duration;
      }
      vid.play().catch(() => {});
    };
    vid.addEventListener("loadedmetadata", onMeta);
    vid.src = cfg.src;
    vid.load();
  }

  function showWebcamBanner(msg) {
    const banner = $("webcamStatusBanner");
    if (!msg) {
      banner.classList.add("hidden");
      banner.textContent = "";
    } else {
      banner.textContent = msg;
      banner.classList.remove("hidden");
    }
  }

  function drawCanvasNotice(title, subtitle) {
    const canvas = $("liveCanvas");
    const ctx = canvas.getContext("2d");
    ctx.fillStyle = "#060b16";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = "rgba(56, 189, 248, 0.3)";
    ctx.lineWidth = 2;
    ctx.strokeRect(24, 24, canvas.width - 48, canvas.height - 48);
    ctx.fillStyle = "#f1f5f9";
    ctx.font = "bold 22px Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText(title, canvas.width / 2, canvas.height / 2 - 12);
    ctx.fillStyle = "#94a3b8";
    ctx.font = "15px Segoe UI, sans-serif";
    ctx.fillText(subtitle, canvas.width / 2, canvas.height / 2 + 22);
    ctx.textAlign = "start";
  }

  function stopWebcam(restoreRecorded = true) {
    state.backendLoopActive = false;
    state.backendInFlight = false;
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    if (state.webcamStream) {
      state.webcamStream.getTracks().forEach((track) => track.stop());
      state.webcamStream = null;
    }
    const rawVid = $("webcamRawVideo");
    rawVid.srcObject = null;
    $("camLiveDot").classList.remove("live");
    showWebcamBanner("");

    if (state.isLiveBackend) {
      fetch(`${state.apiBase}/api/live-reset`, { method: "POST" }).catch(() => {});
    }
    resetClientVisionState();

    if (restoreRecorded && state.recordedReport) {
      state.report = state.recordedReport;
      state.snapshot = state.recordedSnapshot;
      renderMonitor();
      renderOpsTab();
    }
  }

  async function populateCameraDropdown() {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const cams = devices.filter((d) => d.kind === "videoinput");
      const sel = $("cameraDeviceSelect");
      const current = sel.value;
      sel.innerHTML = cams
        .map(
          (cam, idx) =>
            `<option value="${escapeHtml(cam.deviceId)}">${escapeHtml(
              cam.label || `Camera ${idx + 1}`
            )}</option>`
        )
        .join("");
      if (current && cams.some((c) => c.deviceId === current)) {
        sel.value = current;
      }
    } catch (_err) {
      // Ignore enumerate failure
    }
  }

  // Standalone browser vision processing loop for online GitHub Pages mode
  function processClientWebcamFrame() {
    if (state.source !== "webcam" || state.isLiveBackend) return;
    const rawVid = $("webcamRawVideo");
    const canvas = $("liveCanvas");
    const ctx = canvas.getContext("2d");

    if (rawVid.readyState >= 2 && rawVid.videoWidth > 0) {
      if (!camProc.offCanvas) {
        camProc.offCanvas = document.createElement("canvas");
        camProc.offCanvas.width = PROC_W;
        camProc.offCanvas.height = PROC_H;
        camProc.offCtx = camProc.offCanvas.getContext("2d", { willReadFrequently: true });
      }
      const octx = camProc.offCtx;
      octx.save();
      if (state.mirrorCam) {
        octx.translate(PROC_W, 0);
        octx.scale(-1, 1);
      }
      octx.drawImage(rawVid, 0, 0, PROC_W, PROC_H);
      octx.restore();

      const img = octx.getImageData(0, 0, PROC_W, PROC_H);
      const data = img.data;
      const nPix = PROC_W * PROC_H;
      const zoneMap = ensureZoneLookupMap();
      camProc.frameCount += 1;

      const curLuma = new Float32Array(nPix);
      const curMask = new Uint8Array(nPix);
      const heatFrame = new Float32Array(nPix);
      const flowR = new Uint8ClampedArray(nPix);
      const flowG = new Uint8ClampedArray(nPix);
      const flowB = new Uint8ClampedArray(nPix);

      const zoneTotalPx = new Int32Array(6);
      const zoneActivePx = new Int32Array(6);
      const zoneFlowMag = new Float32Array(6);

      const isWarmup = camProc.frameCount <= 3;
      const bgAlpha = isWarmup ? 0.35 : 0.015;

      for (let i = 0; i < nPix; i++) {
        const idx4 = i * 4;
        const luma = 0.299 * data[idx4] + 0.587 * data[idx4 + 1] + 0.114 * data[idx4 + 2];
        curLuma[i] = luma;

        if (camProc.frameCount === 1) {
          camProc.bgLuma[i] = luma;
          camProc.prevLuma[i] = luma;
        }

        const bgDiff = Math.abs(luma - camProc.bgLuma[i]);
        const tmpDiff = Math.abs(luma - camProc.prevLuma[i]);
        const isMoving = tmpDiff > 16;
        const isFg = bgDiff > 24 || isMoving;

        if (!isFg) {
          camProc.bgLuma[i] = camProc.bgLuma[i] * (1 - bgAlpha) + luma * bgAlpha;
        } else {
          camProc.bgLuma[i] = camProc.bgLuma[i] * 0.996 + luma * 0.004;
        }

        if (camProc.frameCount <= 2) {
          camProc.retention[i] = 0;
        } else {
          camProc.retention[i] = Math.max(isFg ? 1.0 : 0.0, camProc.retention[i] * 0.92);
        }

        const fgActive = camProc.retention[i] >= 0.42 ? 1 : 0;
        curMask[i] = fgActive;
        heatFrame[i] = fgActive;

        const zIdx = zoneMap[i];
        if (zIdx >= 0) {
          zoneTotalPx[zIdx] += 1;
          zoneActivePx[zIdx] += fgActive;
          zoneFlowMag[zIdx] += tmpDiff;
        }

        // Spatial-temporal optical flow approximation
        const x = i % PROC_W;
        const y = (i / PROC_W) | 0;
        const gx = x < PROC_W - 1 ? curLuma[i] - data[((i + 1) * 4)] : 0;
        const gy = y < PROC_H - 1 ? curLuma[i] - data[((i + PROC_W) * 4)] : 0;
        const dt = luma - camProc.prevLuma[i];
        const mag = Math.min(255, Math.abs(dt) * 6.5);
        if (mag > 22) {
          const ang = Math.atan2(gy * dt, gx * dt);
          flowR[i] = Math.min(255, Math.round((Math.cos(ang) * 0.5 + 0.5) * mag));
          flowG[i] = Math.min(255, Math.round((Math.sin(ang) * 0.5 + 0.5) * mag));
          flowB[i] = Math.min(255, Math.round(mag * 0.85));
        }

        camProc.prevLuma[i] = luma;
      }

      // Sliding 25-frame heatmap ring
      camProc.heatRing.push(heatFrame);
      for (let i = 0; i < nPix; i++) camProc.heatAccum[i] += heatFrame[i];
      if (camProc.heatRing.length > 25) {
        const oldest = camProc.heatRing.shift();
        for (let i = 0; i < nPix; i++) camProc.heatAccum[i] -= oldest[i];
      }
      let maxHeat = 1e-4;
      for (let i = 0; i < nPix; i++) {
        if (camProc.heatAccum[i] > maxHeat) maxHeat = camProc.heatAccum[i];
      }

      // Render processed offscreen ImageData onto main 960x540 canvas
      const outImg = octx.createImageData(PROC_W, PROC_H);
      const out = outImg.data;
      const feed = state.activeFeed;

      for (let i = 0; i < nPix; i++) {
        const idx4 = i * 4;
        if (feed === "mask") {
          const v = curMask[i] ? 245 : 12;
          out[idx4] = v;
          out[idx4 + 1] = v;
          out[idx4 + 2] = curMask[i] ? 255 : 18;
          out[idx4 + 3] = 255;
        } else if (feed === "heatmap") {
          const hNorm = Math.min(255, Math.max(0, Math.round((camProc.heatAccum[i] / maxHeat) * 255)));
          const lutIdx = hNorm * 3;
          out[idx4] = Math.round(data[idx4] * 0.48 + INFERNO_LUT[lutIdx] * 0.52);
          out[idx4 + 1] = Math.round(data[idx4 + 1] * 0.48 + INFERNO_LUT[lutIdx + 1] * 0.52);
          out[idx4 + 2] = Math.round(data[idx4 + 2] * 0.48 + INFERNO_LUT[lutIdx + 2] * 0.52);
          out[idx4 + 3] = 255;
        } else if (feed === "flow") {
          out[idx4] = Math.min(255, Math.round(data[idx4] * 0.28 + flowR[i] * 0.85));
          out[idx4 + 1] = Math.min(255, Math.round(data[idx4 + 1] * 0.28 + flowG[i] * 0.85));
          out[idx4 + 2] = Math.min(255, Math.round(data[idx4 + 2] * 0.28 + flowB[i] * 0.85));
          out[idx4 + 3] = 255;
        } else {
          out[idx4] = data[idx4];
          out[idx4 + 1] = data[idx4 + 1];
          out[idx4 + 2] = data[idx4 + 2];
          out[idx4 + 3] = 255;
        }
      }
      octx.putImageData(outImg, 0, 0);

      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(camProc.offCanvas, 0, 0, canvas.width, canvas.height);

      // Update live zone predictions every 550ms
      const nowMs = performance.now();
      let activeZones = state.report?.zones || [];
      if (nowMs - camProc.lastMetricsUpdate > 550 || activeZones.length !== 6) {
        camProc.lastMetricsUpdate = nowMs;
        const builtZones = PERSPECTIVE_ZONES.map((pz, idx) => {
          const total = Math.max(1, zoneTotalPx[idx]);
          const occPct = Math.min(99, (zoneActivePx[idx] / total) * 125);
          const avgMotion = zoneFlowMag[idx] / total;
          const density = +((occPct / 100) * 2.4).toFixed(2);
          const pax = Math.round(density * pz.area_m2);
          const prevOcc = camProc.prevZoneOcc[pz.zone_id] ?? occPct;
          const trendPerMin = +Math.max(-0.35, Math.min(0.45, (occPct - prevOcc) * 0.03)).toFixed(3);
          camProc.prevZoneOcc[pz.zone_id] = occPct * 0.7 + prevOcc * 0.3;

          const probPct = +Math.min(98, Math.max(4, occPct * 0.82 + (avgMotion > 8 ? 14 : 4))).toFixed(1);
          const risk =
            probPct >= 75 ? "CRITICAL" : probPct >= 50 ? "HIGH" : probPct >= 25 ? "MODERATE" : "LOW";
          const ttc =
            risk === "CRITICAL" ? 0.0 : trendPerMin > 0.05 && density < 2.0 ? +Math.min(10, (2.0 - density) / trendPerMin).toFixed(2) : null;

          const horizons = [0.5, 1.0, 2.0, 5.0].map((hm, hIdx) => {
            const projD = +Math.min(3.5, Math.max(0.05, density + trendPerMin * hm * 0.75)).toFixed(3);
            const projP = +Math.min(99, Math.max(4, probPct + trendPerMin * hm * 35)).toFixed(1);
            const hRisk =
              projP >= 75 ? "CRITICAL" : projP >= 50 ? "HIGH" : projP >= 25 ? "MODERATE" : "LOW";
            return {
              horizon_label: HORIZON_LABELS[hIdx + 1],
              horizon_min: hm,
              projected_density: projD,
              projected_speed: +(0.35 + avgMotion * 0.06).toFixed(2),
              final_risk: hRisk,
              stampede_probability_pct: projP,
            };
          });

          return {
            zone_id: pz.zone_id,
            zone_name: pz.zone_name,
            subtitle: pz.subtitle,
            current_people: pax,
            current_density: density,
            current_final_risk: risk,
            current_stampede_prob_pct: probPct,
            density_trend_per_min: trendPerMin,
            estimated_ttc_min: ttc,
            horizons,
            guard_action:
              risk === "CRITICAL"
                ? `Deploy guards to ${pz.zone_name} (${pz.subtitle}) immediately (${pax} pax) — halt inflow.`
                : risk === "HIGH"
                ? `Meter inflow into ${pz.zone_name} (${pz.subtitle}) (${pax} pax).`
                : `Routine patrol in ${pz.zone_name} (${pz.subtitle}) — flow clear.`,
            maintenance_recommendation: `${pz.zone_name} (${pz.subtitle}): Live optical monitoring active.`,
          };
        });

        const totalLivePax = builtZones.reduce((s, z) => s + z.current_people, 0);
        const alerts = builtZones
          .filter((z) => z.current_final_risk === "CRITICAL" || z.current_final_risk === "HIGH")
          .map((z) => z.guard_action);
        const ttcs = builtZones.map((z) => z.estimated_ttc_min).filter((v) => v !== null);
        state.report = {
          source: "Live Laptop Camera",
          overall_stampede_prob_pct: Math.max(...builtZones.map((z) => z.current_stampede_prob_pct)),
          earliest_ttc_min: ttcs.length ? Math.min(...ttcs) : null,
          zones: builtZones,
          immediate_alerts: alerts.length ? alerts : ["All camera zones clear; routine patrol active."],
          maintenance_plan: builtZones.map((z) => z.maintenance_recommendation),
        };
        state.snapshot = {
          latest_frame: {
            total_people: totalLivePax,
            zones: builtZones.map((z) => ({
              zone_id: z.zone_id,
              avg_speed_mps: z.horizons[0].projected_speed,
              movement_heading: z.horizons[0].projected_speed > 0.5 ? "Active" : "Stationary",
            })),
          },
        };
        activeZones = builtZones;
        renderMonitor();
        renderOpsTab();
      }

      // Draw crisp 6-zone polygons + HUD onto display canvas
      PERSPECTIVE_ZONES.forEach((pz, idx) => {
        const zState = activeZones[idx];
        const col =
          feed === "mask"
            ? "#38bdf8"
            : feed === "flow"
            ? "#4ade80"
            : feed === "heatmap"
            ? "#fb923c"
            : RISK_BGR_HEX[zState?.current_final_risk || "LOW"] || "#38bdf8";

        ctx.beginPath();
        pz.poly.forEach(([nx, ny], pIdx) => {
          const px = nx * canvas.width;
          const py = ny * canvas.height;
          if (pIdx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.closePath();
        ctx.strokeStyle = col;
        ctx.lineWidth = 2;
        ctx.stroke();

        const x0 = Math.min(...pz.poly.map((p) => p[0] * canvas.width)) + 8;
        const y0 = Math.max(42, Math.min(...pz.poly.map((p) => p[1] * canvas.height)) + 8);
        const tag = `${pz.zone_name} · ${pz.subtitle}`;
        ctx.fillStyle = "rgba(10, 16, 30, 0.85)";
        ctx.fillRect(x0, y0, 175, 22);
        ctx.strokeStyle = col;
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, 175, 22);
        ctx.fillStyle = "#f1f5f9";
        ctx.font = "600 11px Segoe UI, sans-serif";
        ctx.fillText(tag, x0 + 6, y0 + 15);
      });

      // Top HUD banner
      ctx.fillStyle = "rgba(10, 16, 30, 0.86)";
      ctx.fillRect(0, 0, canvas.width, 34);
      ctx.fillStyle = "#38bdf8";
      ctx.font = "bold 13px Consolas, monospace";
      const labelMap = {
        cctv: "LIVE CAMERA  |  6-ZONE OPTICAL TRACKING",
        heatmap: "LIVE CAMERA  |  THERMAL HEATMAP",
        mask: "LIVE CAMERA  |  FOREGROUND MASK",
        flow: "LIVE CAMERA  |  OPTICAL FLOW",
      };
      ctx.fillText(labelMap[feed] || labelMap.cctv, 12, 22);
    }

    state.rafId = requestAnimationFrame(processClientWebcamFrame);
  }

  // Python Starlette backend live webcam loop (YOLOv8n + OpenCV HOG fallback + RF)
  async function runBackendWebcamLoop() {
    state.backendLoopActive = true;
    const rawVid = $("webcamRawVideo");
    const canvas = $("liveCanvas");
    const ctx = canvas.getContext("2d");

    if (!camProc.apiCanvas) {
      camProc.apiCanvas = document.createElement("canvas");
      camProc.apiCanvas.width = 640;
      camProc.apiCanvas.height = 360;
      camProc.apiCtx = camProc.apiCanvas.getContext("2d");
    }

    while (state.backendLoopActive && state.source === "webcam" && state.isLiveBackend) {
      if (rawVid.readyState >= 2 && rawVid.videoWidth > 0 && !state.backendInFlight) {
        state.backendInFlight = true;
        try {
          camProc.apiCtx.drawImage(rawVid, 0, 0, 640, 360);
          const b64 = camProc.apiCanvas.toDataURL("image/jpeg", 0.76);
          const resp = await fetch(`${state.apiBase}/api/live-frame`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              image_b64: b64,
              feed: state.activeFeed,
              mirror: state.mirrorCam,
            }),
          });
          if (resp.ok && state.source === "webcam") {
            const payload = await resp.json();
            const img = new Image();
            img.onload = () => {
              if (state.source === "webcam") {
                ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
              }
            };
            img.src = payload.image_b64;
            state.report = payload.report;
            state.snapshot = payload.latest_video_snapshot;
            renderMonitor();
            renderOpsTab();
          }
        } catch (_err) {
          // Skip frame gracefully on transient error
        } finally {
          state.backendInFlight = false;
        }
      }
      await new Promise((r) => setTimeout(r, 140));
    }
  }

  async function startWebcam(deviceId = "") {
    stopWebcam(false);
    showWebcamBanner("");
    drawCanvasNotice("Starting Laptop Camera...", "Allow camera permission if prompted by your browser.");

    if (!navigator.mediaDevices?.getUserMedia) {
      showWebcamBanner(
        "Camera API unavailable in this browser context. Use HTTPS or http://127.0.0.1:8000, or switch back to Given CCTV Video."
      );
      drawCanvasNotice("Camera API Unavailable", "Open on HTTPS or http://127.0.0.1:8000 to access webcam.");
      return;
    }

    try {
      const constraints = {
        video: deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 960 }, height: { ideal: 540 } }
          : { width: { ideal: 960 }, height: { ideal: 540 } },
        audio: false,
      };
      const stream = await navigator.mediaDevices.getUserMedia(constraints);
      if (state.source !== "webcam") {
        stream.getTracks().forEach((t) => t.stop());
        return;
      }
      state.webcamStream = stream;
      const rawVid = $("webcamRawVideo");
      rawVid.srcObject = stream;
      await rawVid.play();
      $("camLiveDot").classList.add("live");
      await populateCameraDropdown();

      if (state.isLiveBackend) {
        runBackendWebcamLoop();
      } else {
        state.rafId = requestAnimationFrame(processClientWebcamFrame);
      }
    } catch (err) {
      const reason =
        err?.name === "NotAllowedError"
          ? "Camera permission denied. Allow camera access in your browser bar or switch back to Given CCTV Video."
          : err?.name === "NotFoundError"
          ? "No laptop webcam detected on this device. Switch back to Given CCTV Video to review concourse footage."
          : `Unable to start camera (${err?.message || "device busy"}).`;
      showWebcamBanner(reason);
      drawCanvasNotice("Laptop Camera Not Active", reason);
    }
  }

  async function switchSource(newSource) {
    if (newSource === state.source) return;
    state.source = newSource;

    document.querySelectorAll(".source-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.source === newSource);
    });
    updateMediaCaption();

    const stageVid = $("stageVideo");
    const liveCanvas = $("liveCanvas");
    const camControls = $("webcamControls");

    if (newSource === "webcam") {
      stageVid.pause();
      stageVid.classList.add("hidden");
      liveCanvas.classList.remove("hidden");
      camControls.classList.remove("hidden");
      await startWebcam($("cameraDeviceSelect").value);
    } else {
      stopWebcam(true);
      liveCanvas.classList.add("hidden");
      camControls.classList.add("hidden");
      stageVid.classList.remove("hidden");
      stageVid.src = (TACTICAL_FEEDS[state.activeFeed] || TACTICAL_FEEDS.cctv).src;
      stageVid.play().catch(() => {});
    }
  }

  async function tryHealthProbe(baseUrl, timeoutMs) {
    try {
      const ctrl = new AbortController();
      const tid = setTimeout(() => ctrl.abort(), timeoutMs);
      const hResp = await fetch(`${baseUrl}/api/health`, { signal: ctrl.signal });
      clearTimeout(tid);
      return hResp.ok;
    } catch (_err) {
      return false;
    }
  }

  async function loadAllData(customBase = "") {
    let connected = false;
    let chosenBase = customBase.replace(/\/$/, "");

    if (chosenBase) {
      connected = await tryHealthProbe(chosenBase, 1500);
    } else if (window.location.protocol.startsWith("http")) {
      const isLocalOrigin =
        window.location.hostname === "127.0.0.1" || window.location.hostname === "localhost";
      if (isLocalOrigin && (await tryHealthProbe("", 1500))) {
        chosenBase = "";
        connected = true;
      } else if (!isLocalOrigin && (await tryHealthProbe("http://127.0.0.1:8000", 900))) {
        chosenBase = "http://127.0.0.1:8000";
        connected = true;
      }
    }

    if (connected) {
      try {
        const dashResp = await fetch(`${chosenBase}/api/dashboard-data?policy=conservative`);
        if (dashResp.ok) {
          const payload = await dashResp.json();
          state.apiBase = chosenBase;
          state.recordedReport = payload.report;
          state.recordedSnapshot = payload.latest_video_snapshot;
          state.isLiveBackend = true;
        } else {
          connected = false;
        }
      } catch (_err) {
        connected = false;
      }
    }

    if (!connected) {
      state.isLiveBackend = false;
      const [repRes, snapRes] = await Promise.all([
        fetch("assets/surgesense_forecast_report.json"),
        fetch("assets/surgesense_predictions.json").catch(() => null),
      ]);
      state.recordedReport = await repRes.json();
      if (snapRes && snapRes.ok) {
        state.recordedSnapshot = await snapRes.json();
      }
    }

    if (state.source === "recorded") {
      state.report = state.recordedReport;
      state.snapshot = state.recordedSnapshot;
      renderMonitor();
      renderOpsTab();
    }

    $("backendStatusDot").className = `dot ${state.isLiveBackend ? "dot-live" : "dot-static"}`;
    $("backendStatusText").textContent = state.isLiveBackend ? "Live AI Engine" : "Online Monitor";
  }

  function wireEvents() {
    const tickClock = () => {
      $("liveClock").textContent = new Date().toLocaleTimeString();
    };
    tickClock();
    setInterval(tickClock, 1000);

    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t === btn));
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${target}`);
        });
      });
    });

    document.querySelectorAll(".source-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchSource(btn.dataset.source));
    });

    $("cameraDeviceSelect").addEventListener("change", (e) => {
      if (state.source === "webcam") startWebcam(e.target.value);
    });

    $("mirrorCamBtn").addEventListener("click", () => {
      state.mirrorCam = !state.mirrorCam;
      $("mirrorCamBtn").textContent = `Mirror: ${state.mirrorCam ? "ON" : "OFF"}`;
    });

    $("stopWebcamBtn").addEventListener("click", () => switchSource("recorded"));

    document.querySelectorAll(".pill-btn[data-feed]").forEach((btn) => {
      btn.addEventListener("click", () => switchVideoFeed(btn.dataset.feed));
    });

    document.querySelectorAll(".horizon-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.horizonIdx = Number(btn.dataset.h);
        renderMonitor();
      });
    });

    const playBtn = $("playHorizonsBtn");
    playBtn.addEventListener("click", () => {
      if (state.playTimer) {
        clearInterval(state.playTimer);
        state.playTimer = null;
        playBtn.textContent = "Play";
      } else {
        playBtn.textContent = "Pause";
        state.playTimer = setInterval(() => {
          state.horizonIdx = (state.horizonIdx + 1) % 5;
          renderMonitor();
        }, 1500);
      }
    });

    $("dispatchGuardBtn").addEventListener("click", () => {
      const msg = $("overallAlertText").textContent;
      logDispatch(msg);
      const fb = $("dispatchFeedback");
      fb.textContent = "Guard team dispatched & logged ✓";
      fb.classList.remove("hidden");
      setTimeout(() => fb.classList.add("hidden"), 4000);
    });

    $("connectBackendBtn").addEventListener("click", () => {
      const url = $("backendUrlInput").value.trim();
      loadAllData(url);
    });

    $("videoUploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const statusEl = $("uploadStatus");
      if (!state.isLiveBackend) {
        statusEl.textContent =
          "Connect your local CrowdPulse Python server (e.g. http://127.0.0.1:8000) to run live analysis on new uploads.";
        return;
      }
      const file = $("videoFileInput").files?.[0];
      if (!file) {
        statusEl.textContent = "Select an .mp4 CCTV clip first.";
        return;
      }
      statusEl.textContent = `Processing ${file.name} in background AI engine...`;
      const fd = new FormData();
      fd.append("file", file);
      fd.append("policy", "conservative");
      try {
        const resp = await fetch(`${state.apiBase}/api/analyze-video`, { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) {
          statusEl.textContent = `Error: ${data.error || resp.statusText}`;
          return;
        }
        state.recordedReport = data.report;
        if (state.source === "recorded") {
          state.report = data.report;
          renderMonitor();
          renderOpsTab();
        }
        statusEl.textContent = `Updated predictions from ${file.name} (${data.report.frames_evaluated} frames).`;
      } catch (err) {
        statusEl.textContent = `Upload failed: ${err.message}`;
      }
    });
  }

  window.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    loadAllData("");
  });
})();
