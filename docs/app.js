/* CrowdPulse Command-Center Frontend Controller (Live Starlette RF + Static Online Fallback) */
(() => {
  "use strict";

  const RISK_COLORS = {
    LOW: "#22c55e",
    MODERATE: "#eab308",
    HIGH: "#f97316",
    CRITICAL: "#ef4444",
  };
  const RISK_ORDER = { LOW: 0, MODERATE: 1, HIGH: 2, CRITICAL: 3 };
  const ORDER_TO_RISK = ["LOW", "MODERATE", "HIGH", "CRITICAL"];
  const GAUGE_CIRC = 2 * Math.PI * 48; // ~301.59

  const MEDIA_CONFIG = {
    video: {
      type: "video",
      src: "assets/surgesense_annotated_output.mp4",
      caption: "Tiled yolov8s.pt (45 frames · 10 fps · H.264 / avc1)",
    },
    snapshot: {
      type: "image",
      src: "assets/surgesense_snapshot.png",
      caption: "Annotated Frame #45 — 90 tracked pedestrians across 6 perspective zones",
    },
    forecast: {
      type: "image",
      src: "assets/surgesense_forecast_chart.png",
      caption: "Multi-Horizon Density & Stampede Probability Curves (Now to +5m)",
    },
    eval: {
      type: "image",
      src: "assets/surgesense_model_eval.png",
      caption: "4-Class OOF Confusion Matrix, RF Feature Importances & Zone Comparison",
    },
  };

  const SIM_PRESETS = {
    calm: { density: 0.25, growth: -0.20, speed: 1.00, flow: 0.12, accel: 0.0, bottleneck: 0.04 },
    crush: { density: 2.55, growth: 0.00, speed: 0.25, flow: 0.78, accel: -0.5, bottleneck: 0.55 },
    panic: { density: 1.65, growth: 2.20, speed: 2.40, flow: 0.85, accel: 1.8, bottleneck: 0.48 },
  };

  const state = {
    apiBase: "",
    isLiveBackend: false,
    policy: "conservative",
    horizonIdx: 0, // 0=Now, 1=+30s, 2=+1m, 3=+2m, 4=+5m
    selectedZoneId: "zone_5",
    playTimer: null,
    simDebounce: null,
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

  function combineRisks(crRisk, rfRisk, policy) {
    const s1 = RISK_ORDER[crRisk] ?? 1;
    const s2 = RISK_ORDER[rfRisk] ?? 1;
    if (policy === "rf_primary") {
      return crRisk === "CRITICAL" ? "CRITICAL" : rfRisk;
    }
    if (policy === "average") {
      return ORDER_TO_RISK[Math.floor((s1 + s2 + 1) / 2)] || "MODERATE";
    }
    return ORDER_TO_RISK[Math.max(s1, s2)] || "MODERATE";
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
    if (hIdx === 0) {
      const snapZ = snapMap[zone.zone_id];
      const crCat =
        snapZ?.crowd_rise_category ||
        (zone.current_crowd_rise <= 30
          ? "LOW"
          : zone.current_crowd_rise <= 60
          ? "MODERATE"
          : zone.current_crowd_rise <= 80
          ? "HIGH"
          : "CRITICAL");
      const finalRisk = combineRisks(crCat, zone.current_rf_risk, state.policy);
      const rfProbs = snapZ?.rf_probabilities || {
        CRITICAL: zone.current_rf_risk === "CRITICAL" ? 0.85 : 0.05,
        HIGH: zone.current_rf_risk === "HIGH" ? 0.72 : 0.1,
        MODERATE: zone.current_rf_risk === "MODERATE" ? 0.78 : 0.05,
        LOW: zone.current_rf_risk === "LOW" ? 0.8 : 0.0,
      };
      return {
        label: "Now",
        density: zone.current_density,
        occupancy: zone.current_occupancy_pct,
        crowdRiseScore: zone.current_crowd_rise,
        crowdRiseCat: crCat,
        rfCat: zone.current_rf_risk,
        rfProbs,
        finalRisk,
        probPct: zone.current_stampede_prob_pct,
        subscores: snapZ?.crowd_rise_subscores || {
          O_s: Math.min(100, (zone.current_density / 2.5) * 100).toFixed(1),
          G_s: 0.0,
          M_s: Math.min(100, zone.current_crowd_rise * 0.8).toFixed(1),
          B_s: Math.min(100, zone.historical_choke_score_pct * 0.7).toFixed(1),
        },
        heading: snapZ?.movement_heading || "Stationary",
        speed: snapZ?.avg_speed_mps ?? 0.6,
      };
    }

    const h = zone.horizons[hIdx - 1];
    const finalRisk = combineRisks(h.crowd_rise_category, h.rf_category, state.policy);
    return {
      label: h.horizon_label,
      density: h.projected_density,
      occupancy: h.projected_occupancy_pct,
      crowdRiseScore: h.crowd_rise_score,
      crowdRiseCat: h.crowd_rise_category,
      rfCat: h.rf_category,
      rfProbs: h.rf_probabilities,
      finalRisk,
      probPct: h.stampede_probability_pct,
      subscores: {
        O_s: Math.min(100, (h.projected_density / 2.5) * 100).toFixed(1),
        G_s: Math.max(0, zone.density_trend_per_min * 25).toFixed(1),
        M_s: Math.min(100, h.projected_speed * 22).toFixed(1),
        B_s: Math.min(100, h.projected_bottleneck * 100).toFixed(1),
      },
      heading: "Projected",
      speed: h.projected_speed,
    };
  }

  function renderProbBarsHtml(rfProbs) {
    return ["CRITICAL", "HIGH", "MODERATE", "LOW"]
      .map((lbl) => {
        const val = Math.round((rfProbs?.[lbl] ?? 0) * 100);
        const col = RISK_COLORS[lbl];
        return `
          <div class="prob-bar-row">
            <span class="mono" style="color:${col}; font-weight:700;">${lbl}</span>
            <div class="progress-track" style="margin-top:0; height:8px;">
              <div class="progress-fill" style="width:${val}%; background:${col};"></div>
            </div>
            <span class="mono" style="text-align:right;">${val}%</span>
          </div>
        `;
      })
      .join("");
  }

  function renderDashboard() {
    const r = state.report;
    if (!r) return;
    const snapMap = getZoneSnapshotMap();

    // Update Horizon button active state
    document.querySelectorAll(".horizon-btn").forEach((btn) => {
      btn.classList.toggle("active", Number(btn.dataset.h) === state.horizonIdx);
    });

    // Compute Peak Prob & Overall Risk at active horizon
    let peakProb = 0;
    let peakRisk = "LOW";
    let worstZone = r.zones[0];
    const computedZones = r.zones.map((z) => {
      const zState = getZoneStateAtHorizon(z, state.horizonIdx, snapMap);
      if (zState.probPct >= peakProb) {
        peakProb = zState.probPct;
        worstZone = z;
      }
      if ((RISK_ORDER[zState.finalRisk] ?? 0) > (RISK_ORDER[peakRisk] ?? 0)) {
        peakRisk = zState.finalRisk;
      }
      return { zone: z, st: zState };
    });

    // Gauge & Overall Risk Card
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
      "Monitoring crowd flow across all 6 perspective zones.";

    // System Benchmarks KPIs
    const ev = r.evaluation;
    const latestFrame = state.snapshot?.latest_frame;
    $("kpiTotalPax").textContent = latestFrame ? `${latestFrame.total_people} pax` : `${r.zones.reduce((a, b) => a + b.current_people, 0)} pax`;
    $("kpiAvgPax").textContent = state.snapshot?.avg_people_per_frame ? `${state.snapshot.avg_people_per_frame}/frame` : "~89.9/frame";
    $("kpiCvAcc").textContent = `${(ev.cv_accuracy_mean * 100).toFixed(2)}% ± ${(ev.cv_accuracy_std * 100).toFixed(2)}%`;
    $("kpiHoldoutAcc").textContent = `${(ev.holdout_accuracy * 100).toFixed(1)}%`;
    $("kpiAgreement").textContent = `${ev.crowd_rise_vs_rf_agreement_pct.toFixed(2)}%`;
    $("kpiEarliestTtc").textContent =
      r.earliest_ttc_min !== null && r.earliest_ttc_min !== undefined
        ? `${Number(r.earliest_ttc_min).toFixed(2)} min`
        : "Stable";

    // Render 2x3 Zone Grid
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
        renderDashboard();
      });
    });

    // Selected Zone Deep Dive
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
    $("zoneDetailStats").textContent =
      `Pax: ${z.current_people} | Density: ${st.density.toFixed(3)} pax/m² | Trend: ${z.density_trend_per_min >= 0 ? "+" : ""}${z.density_trend_per_min.toFixed(3)}/m | Choke Prior: ${z.historical_choke_score_pct.toFixed(1)}% | Speed: ${Number(st.speed).toFixed(2)} m/s (${st.heading}) | TTC: ${zTtc}`;

    const dBadge = $("zoneDetailBadge");
    dBadge.textContent = st.finalRisk;
    dBadge.className = `risk-pill risk-${st.finalRisk}`;

    $("rfProbaBars").innerHTML = renderProbBarsHtml(st.rfProbs);
    $("crSubscoresRow").innerHTML = `
      <div class="subscore-chip"><div class="lbl">O_s Occ</div><div class="val">${Number(st.subscores.O_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">G_s Grw</div><div class="val">${Number(st.subscores.G_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">M_s Mov</div><div class="val">${Number(st.subscores.M_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">B_s Bnk</div><div class="val">${Number(st.subscores.B_s).toFixed(1)}</div></div>
    `;
    $("zoneGuardText").textContent = z.guard_action;
    $("zoneMaintText").textContent = z.maintenance_recommendation;
  }

  function renderRfAnalytics() {
    const r = state.report;
    if (!r) return;
    const ev = r.evaluation;

    // 4x4 Confusion Matrix
    const labels = ev.labels || ["LOW", "MODERATE", "HIGH", "CRITICAL"];
    const cm = ev.confusion_matrix || [];
    const flatMax = Math.max(1, ...cm.flat());
    let cmHtml = `<thead><tr><th>Actual \\ Pred</th>${labels
      .map((l) => `<th>${l.slice(0, 4)}</th>`)
      .join("")}</tr></thead><tbody>`;
    cm.forEach((row, rIdx) => {
      cmHtml += `<tr><th>${labels[rIdx].slice(0, 4)}</th>`;
      row.forEach((val, cIdx) => {
        const intensity = val / flatMax;
        const alpha = (0.08 + intensity * 0.72).toFixed(2);
        const bg =
          rIdx === cIdx
            ? `rgba(56, 189, 248, ${alpha})`
            : val > 0
            ? `rgba(249, 115, 22, ${(0.12 + intensity * 0.45).toFixed(2)})`
            : "rgba(15, 23, 42, 0.5)";
        cmHtml += `<td style="background:${bg}; font-weight:${val > 0 ? "800" : "400"};">${val}</td>`;
      });
      cmHtml += "</tr>";
    });
    cmHtml += "</tbody>";
    $("confusionMatrixTable").innerHTML = cmHtml;

    // Feature Importances
    const sortedFi = Object.entries(ev.feature_importances || {}).sort((a, b) => b[1] - a[1]);
    $("featureImportanceBars").innerHTML = sortedFi
      .map(([name, val]) => {
        const pct = (val * 100).toFixed(1);
        const clean = name.replace(/_/g, " ").replace(/\b\w/g, (m) => m.toUpperCase());
        return `
          <div class="prob-bar-row" style="grid-template-columns:110px 1fr 52px;">
            <span>${escapeHtml(clean)}</span>
            <div class="progress-track" style="margin-top:0; height:8px;">
              <div class="progress-fill" style="width:${Math.min(100, val * 100 * 2)}%; background:var(--sky);"></div>
            </div>
            <span class="mono" style="text-align:right; font-weight:700;">${pct}%</span>
          </div>
        `;
      })
      .join("");

    // Divergence Table
    const examples = ev.disagreement_examples || [];
    $("divergenceBody").innerHTML = examples.length
      ? examples
          .map(
            (ex) => `
          <tr>
            <td class="mono">#${ex.frame}</td>
            <td class="mono">${escapeHtml(ex.zone_id)}</td>
            <td class="mono">${Number(ex.density).toFixed(3)} pax/m²</td>
            <td class="mono">${Number(ex.growth_rate).toFixed(2)}/s</td>
            <td class="mono">${Number(ex.bottleneck).toFixed(3)}</td>
            <td><span class="risk-pill risk-${escapeHtml(ex.crowd_rise_cat)}">${escapeHtml(ex.crowd_rise_cat)}</span> <span class="mono muted">(${ex.crowd_rise_score})</span></td>
            <td><span class="risk-pill risk-${escapeHtml(ex.rf_cat)}">${escapeHtml(ex.rf_cat)}</span></td>
            <td>${escapeHtml(ex.reason)}</td>
          </tr>
        `
          )
          .join("")
      : `<tr><td colspan="8" class="muted">No divergence cases recorded.</td></tr>`;
  }

  function renderForecastTable() {
    const r = state.report;
    if (!r) return;
    $("fullForecastBody").innerHTML = r.zones
      .map((z) => {
        const hMap = {};
        z.horizons.forEach((h) => {
          hMap[h.horizon_label] = h;
        });
        const ttc =
          z.estimated_ttc_min !== null && z.estimated_ttc_min !== undefined
            ? `${Number(z.estimated_ttc_min).toFixed(2)}m`
            : "Stable";
        return `
          <tr>
            <td><strong>${escapeHtml(z.zone_name)}:</strong> ${escapeHtml(z.subtitle)}</td>
            <td class="mono">${z.current_people}</td>
            <td class="mono">${z.current_density.toFixed(2)}</td>
            <td class="mono">${z.density_trend_per_min >= 0 ? "+" : ""}${z.density_trend_per_min.toFixed(3)}</td>
            <td class="mono">${z.historical_choke_score_pct.toFixed(1)}%</td>
            <td class="mono"><strong>${z.current_stampede_prob_pct.toFixed(1)}%</strong></td>
            <td class="mono">${hMap["+30s"].stampede_probability_pct.toFixed(1)}%</td>
            <td class="mono">${hMap["+1m"].stampede_probability_pct.toFixed(1)}%</td>
            <td class="mono">${hMap["+2m"].stampede_probability_pct.toFixed(1)}%</td>
            <td class="mono">${hMap["+5m"].stampede_probability_pct.toFixed(1)}%</td>
            <td><span class="risk-pill risk-${escapeHtml(z.current_final_risk)}">${escapeHtml(z.current_final_risk)}</span></td>
            <td class="mono"><strong>${ttc}</strong></td>
          </tr>
        `;
      })
      .join("");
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
        <button class="btn ack-btn" data-idx="${idx}">Acknowledge</button>
      </div>
    `
      )
      .join("");

    $("alertsQueueList")
      .querySelectorAll(".ack-btn")
      .forEach((btn) => {
        btn.addEventListener("click", () => {
          btn.textContent = "Acknowledged ✓";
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

  // Client-side exact CROWD-RISE + calibrated RF mirror (used only when live backend is offline)
  function evaluateClientFallback(d, g, spd, flow, acc, bnk, policy) {
    const o_s = Math.min(100, Math.max(0, (d / 2.5) * 100));
    const g_s = Math.min(100, Math.max(0, (Math.max(g, 0) / 3.0) * 100));
    const spdN = Math.min(1, Math.max(0, spd / 3.0));
    const accN = Math.min(1, Math.max(0, Math.abs(acc) / 2.5));
    const m_s = Math.min(100, Math.max(0, (0.5 * flow + 0.3 * spdN + 0.2 * accN) * 100));
    const b_s = Math.min(100, Math.max(0, bnk * 100));
    const crScore = +(0.4 * o_s + 0.3 * g_s + 0.2 * m_s + 0.1 * b_s).toFixed(2);
    const crCat =
      crScore <= 30 ? "LOW" : crScore <= 60 ? "MODERATE" : crScore <= 80 ? "HIGH" : "CRITICAL";

    // Approximate learned Random Forest probabilities across physical regimes
    let pC = 0.02, pH = 0.05, pM = 0.15, pL = 0.78;
    if ((d >= 1.8 && bnk >= 0.3) || d >= 2.0 || (d >= 1.45 && flow >= 0.7 && g >= 1.0)) {
      pC = 0.92; pH = 0.06; pM = 0.02; pL = 0.0;
    } else if (d >= 1.2 || (d >= 0.9 && bnk >= 0.42) || (spd >= 1.75 && flow >= 0.55)) {
      pC = 0.22; pH = 0.68; pM = 0.09; pL = 0.01;
    } else if (d >= 0.55 || g >= 0.45 || (d >= 0.35 && flow >= 0.35)) {
      pC = 0.02; pH = 0.10; pM = 0.82; pL = 0.06;
    }
    const rfProbs = { CRITICAL: pC, HIGH: pH, MODERATE: pM, LOW: pL };
    const rfCat = Object.entries(rfProbs).sort((a, b) => b[1] - a[1])[0][0];
    const finalRisk = combineRisks(crCat, rfCat, policy);
    const rfDanger = 100 * pC + 52 * pH + 16 * pM;
    const probPct = Math.min(100, Math.max(0, +(0.65 * rfDanger + 0.25 * crScore + 0.1 * (bnk * 100)).toFixed(1)));
    return {
      crowd_rise_score: crScore,
      crowd_rise_subscores: { O_s: +o_s.toFixed(2), G_s: +g_s.toFixed(2), M_s: +m_s.toFixed(2), B_s: +b_s.toFixed(2) },
      crowd_rise_category: crCat,
      rf_category: rfCat,
      rf_probabilities: rfProbs,
      final_risk: finalRisk,
      stampede_probability_pct: probPct,
      source: "client-mirror",
    };
  }

  function updateSimulatorUI(res) {
    $("simModeTag").textContent = res.source === "live" ? "Live Python RF API" : "Online Client Estimator";
    $("simCrScore").textContent = Number(res.crowd_rise_score).toFixed(1);
    const crBadge = $("simCrCat");
    crBadge.textContent = res.crowd_rise_category;
    crBadge.className = `risk-pill risk-${res.crowd_rise_category}`;

    const rfBadge = $("simRfCat");
    rfBadge.textContent = res.rf_category;
    rfBadge.className = `risk-pill risk-${res.rf_category}`;

    const fBadge = $("simFinalRisk");
    fBadge.textContent = res.final_risk;
    fBadge.className = `risk-pill risk-${res.final_risk}`;
    $("simStampedeProb").textContent = `${Number(res.stampede_probability_pct).toFixed(1)}%`;
    $("simRfBars").innerHTML = renderProbBarsHtml(res.rf_probabilities);

    const sub = res.crowd_rise_subscores;
    $("simSubscores").innerHTML = `
      <div class="subscore-chip"><div class="lbl">O_s (40%)</div><div class="val">${Number(sub.O_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">G_s (30%)</div><div class="val">${Number(sub.G_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">M_s (20%)</div><div class="val">${Number(sub.M_s).toFixed(1)}</div></div>
      <div class="subscore-chip"><div class="lbl">B_s (10%)</div><div class="val">${Number(sub.B_s).toFixed(1)}</div></div>
    `;

    if (RISK_ORDER[res.rf_category] > RISK_ORDER[res.crowd_rise_category]) {
      $("simInsightText").textContent =
        `Non-linear RF escalated risk (${res.crowd_rise_category} -> ${res.rf_category}) even though CROWD-RISE scored ${Number(res.crowd_rise_score).toFixed(1)}/100.`;
    } else {
      $("simInsightText").textContent =
        `CROWD-RISE (${res.crowd_rise_category}) and Random Forest (${res.rf_category}) aligned under ${state.policy} fusion.`;
    }
  }

  async function runSimulator() {
    const density = parseFloat($("slDensity").value);
    const growth_rate = parseFloat($("slGrowth").value);
    const speed = parseFloat($("slSpeed").value);
    const flow_score = parseFloat($("slFlow").value);
    const acceleration = parseFloat($("slAccel").value);
    const bottleneck = parseFloat($("slBottleneck").value);

    $("valDensity").textContent = density.toFixed(2);
    $("valGrowth").textContent = growth_rate.toFixed(2);
    $("valSpeed").textContent = speed.toFixed(2);
    $("valFlow").textContent = flow_score.toFixed(2);
    $("valAccel").textContent = acceleration.toFixed(2);
    $("valBottleneck").textContent = bottleneck.toFixed(2);

    if (state.isLiveBackend) {
      try {
        const resp = await fetch(`${state.apiBase}/api/rf-predict`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            density,
            growth_rate,
            speed,
            flow_score,
            acceleration,
            bottleneck,
            policy: state.policy,
          }),
        });
        if (resp.ok) {
          const data = await resp.json();
          data.source = "live";
          updateSimulatorUI(data);
          return;
        }
      } catch (_err) {
        // Fall through to client estimator silently
      }
    }

    updateSimulatorUI(
      evaluateClientFallback(density, growth_rate, speed, flow_score, acceleration, bottleneck, state.policy)
    );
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
          const dashResp = await fetch(`${state.apiBase}/api/dashboard-data?policy=${state.policy}`);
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
      ? "Live Python RF Engine"
      : "Online Showcase Mode";

    renderDashboard();
    renderRfAnalytics();
    renderForecastTable();
    renderOpsTab();
    runSimulator();
  }

  function wireEvents() {
    // Clock
    const tickClock = () => {
      $("liveClock").textContent = new Date().toLocaleTimeString();
    };
    tickClock();
    setInterval(tickClock, 1000);

    // Top Navigation Tabs
    document.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".nav-tab").forEach((t) => t.classList.toggle("active", t === btn));
        document.querySelectorAll(".tab-panel").forEach((panel) => {
          panel.classList.toggle("active", panel.id === `tab-${target}`);
        });
      });
    });

    // Media Switcher
    document.querySelectorAll(".pill-btn[data-media]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cfg = MEDIA_CONFIG[btn.dataset.media];
        if (!cfg) return;
        document.querySelectorAll(".pill-btn[data-media]").forEach((b) => b.classList.toggle("active", b === btn));
        $("mediaCaption").textContent = cfg.caption;
        const vid = $("stageVideo");
        const img = $("stageImage");
        if (cfg.type === "video") {
          img.classList.add("hidden");
          vid.classList.remove("hidden");
          vid.play().catch(() => {});
        } else {
          vid.pause();
          vid.classList.add("hidden");
          img.src = cfg.src;
          img.classList.remove("hidden");
        }
      });
    });

    // Horizon Buttons + Play/Pause
    document.querySelectorAll(".horizon-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.horizonIdx = Number(btn.dataset.h);
        renderDashboard();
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
          renderDashboard();
        }, 1500);
      }
    });

    // Policy Switcher
    $("policySelect").addEventListener("change", async (e) => {
      state.policy = e.target.value;
      if (state.isLiveBackend) {
        try {
          const resp = await fetch(`${state.apiBase}/api/dashboard-data?policy=${state.policy}`);
          if (resp.ok) {
            const payload = await resp.json();
            state.report = payload.report;
          }
        } catch (_err) {
          // ignore
        }
      }
      renderDashboard();
      runSimulator();
    });

    // Dispatch Guard Team
    $("dispatchGuardBtn").addEventListener("click", () => {
      const msg = $("overallAlertText").textContent;
      logDispatch(msg);
      const fb = $("dispatchFeedback");
      fb.textContent = "Guard team dispatched & recorded in Ops Log ✓";
      fb.classList.remove("hidden");
      setTimeout(() => fb.classList.add("hidden"), 4000);
    });

    // RF Sliders & Presets
    ["slDensity", "slGrowth", "slSpeed", "slFlow", "slAccel", "slBottleneck"].forEach((id) => {
      $(id).addEventListener("input", () => {
        clearTimeout(state.simDebounce);
        state.simDebounce = setTimeout(runSimulator, 70);
      });
    });

    document.querySelectorAll(".preset-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const p = SIM_PRESETS[btn.dataset.preset];
        if (!p) return;
        $("slDensity").value = p.density;
        $("slGrowth").value = p.growth;
        $("slSpeed").value = p.speed;
        $("slFlow").value = p.flow;
        $("slAccel").value = p.accel;
        $("slBottleneck").value = p.bottleneck;
        runSimulator();
      });
    });

    // Download JSON
    $("downloadReportBtn").addEventListener("click", () => {
      if (!state.report) return;
      const blob = new Blob([JSON.stringify(state.report, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "surgesense_forecast_report.json";
      a.click();
      URL.revokeObjectURL(url);
    });

    // Connect Backend Button
    $("connectBackendBtn").addEventListener("click", () => {
      const url = $("backendUrlInput").value.trim();
      loadAllData(url);
    });

    // Live Video Upload
    $("videoUploadForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      const statusEl = $("uploadStatus");
      if (!state.isLiveBackend) {
        statusEl.textContent =
          "Online Showcase Mode active — start local `uvicorn server:app --port 8000` and click Connect Backend to run live YOLOv8s inference on custom uploads.";
        return;
      }
      const file = $("videoFileInput").files?.[0];
      if (!file) {
        statusEl.textContent = "Select an .mp4 CCTV clip first.";
        return;
      }
      statusEl.textContent = `Running live YOLOv8s extraction + Random Forest training on ${file.name}...`;
      const fd = new FormData();
      fd.append("file", file);
      fd.append("policy", state.policy);
      try {
        const resp = await fetch(`${state.apiBase}/api/analyze-video`, { method: "POST", body: fd });
        const data = await resp.json();
        if (!resp.ok) {
          statusEl.textContent = `Error: ${data.error || resp.statusText}`;
          return;
        }
        state.report = data.report;
        renderDashboard();
        renderRfAnalytics();
        renderForecastTable();
        renderOpsTab();
        statusEl.textContent = `Analysis complete for ${file.name} (${data.report.frames_evaluated} frames). Dashboard updated!`;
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
