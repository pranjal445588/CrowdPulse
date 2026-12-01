/* CrowdPulse Live Security Monitor Controller (Background RF+CROWD-RISE Engine) */
(() => {
  "use strict";

  const RISK_COLORS = {
    LOW: "#22c55e",
    MODERATE: "#eab308",
    HIGH: "#f97316",
    CRITICAL: "#ef4444",
  };
  const RISK_ORDER = { LOW: 0, MODERATE: 1, HIGH: 2, CRITICAL: 3 };
  const GAUGE_CIRC = 2 * Math.PI * 48; // ~301.59

  const TACTICAL_FEEDS = {
    cctv: {
      src: "assets/surgesense_annotated_output.mp4",
      caption: "Live Annotated CCTV · 6-Zone Tracking & Heading Vectors",
    },
    heatmap: {
      src: "assets/surgesense_heatmap_output.mp4",
      caption: "Thermal Heatmap · High-Density Hotspot Intensity",
    },
    mask: {
      src: "assets/surgesense_mask_output.mp4",
      caption: "Foreground Mask · Crowd Silhouettes & Congestion Fill",
    },
    flow: {
      src: "assets/surgesense_flow_output.mp4",
      caption: "Optical Flow · Movement Speed, Direction & Stall Zones",
    },
  };

  const HORIZON_LABELS = ["Now", "+30s", "+1m", "+2m", "+5m"];

  const state = {
    apiBase: "",
    isLiveBackend: false,
    horizonIdx: 0,
    selectedZoneId: "zone_5",
    playTimer: null,
    report: null,
    snapshot: null,
    opsLog: [],
  };

  const $ = (id) => document.getElementById(id);

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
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

    // Overall Gauge & Priority Guard Directive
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

    // Tactical Situation Summary KPIs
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

    // Render 2x3 Perspective Zone Grid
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

    // Selected Zone Tactical Brief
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

  function switchVideoFeed(feedKey) {
    const cfg = TACTICAL_FEEDS[feedKey];
    if (!cfg) return;
    document.querySelectorAll(".pill-btn[data-feed]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.feed === feedKey);
    });
    $("mediaCaption").textContent = cfg.caption;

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

  async function loadAllData(customBase = "") {
    state.apiBase = customBase.replace(/\/$/, "");
    let connected = false;

    if (window.location.protocol.startsWith("http")) {
      try {
        const ctrl = new AbortController();
        const tid = setTimeout(() => ctrl.abort(), 1600);
        const hResp = await fetch(`${state.apiBase}/api/health`, { signal: ctrl.signal });
        clearTimeout(tid);
        if (hResp.ok) {
          const dashResp = await fetch(`${state.apiBase}/api/dashboard-data?policy=conservative`);
          if (dashResp.ok) {
            const payload = await dashResp.json();
            state.report = payload.report;
            state.snapshot = payload.latest_video_snapshot;
            state.isLiveBackend = true;
            connected = true;
          }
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
      state.report = await repRes.json();
      if (snapRes && snapRes.ok) {
        state.snapshot = await snapRes.json();
      }
    }

    $("backendStatusDot").className = `dot ${state.isLiveBackend ? "dot-live" : "dot-static"}`;
    $("backendStatusText").textContent = state.isLiveBackend
      ? "Live AI Engine"
      : "Online Monitor";

    renderMonitor();
    renderOpsTab();
  }

  function wireEvents() {
    const tickClock = () => {
      $("liveClock").textContent = new Date().toLocaleTimeString();
    };
    tickClock();
    setInterval(tickClock, 1000);

    // 2 Tactical Tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t === btn));
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${target}`);
        });
      });
    });

    // 4 Tactical Video Feeds
    document.querySelectorAll(".pill-btn[data-feed]").forEach((btn) => {
      btn.addEventListener("click", () => switchVideoFeed(btn.dataset.feed));
    });

    // Horizon Timeline + Play/Pause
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

    // Guard Dispatch Action
    $("dispatchGuardBtn").addEventListener("click", () => {
      const msg = $("overallAlertText").textContent;
      logDispatch(msg);
      const fb = $("dispatchFeedback");
      fb.textContent = "Guard team dispatched & logged ✓";
      fb.classList.remove("hidden");
      setTimeout(() => fb.classList.add("hidden"), 4000);
    });

    // Optional Backend URL Connect + Video Upload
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
        state.report = data.report;
        renderMonitor();
        renderOpsTab();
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
