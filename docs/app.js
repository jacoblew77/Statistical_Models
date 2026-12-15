(() => {
  "use strict";

  const TZ = "America/Phoenix"; // Permanent MST (UTC-7, no DST)
  const HOUR_MS = 3600 * 1000;

  const state = {
    index: null,
    stationId: "ASBTP",
    modelKey: "hrrr",
    liveCache: {},
    replayCache: {},
    replayLockedMaxYByStation: {},
    replayInits: [],
    replayIdx: 0,
    liveChart: null,
    replayChart: null,
  };

  // Custom vertical dashed reference line plugin ("NOW" or "INIT XXZ")
  const verticalLinePlugin = {
    id: "verticalLinePlugin",
    afterDatasetsDraw(chart, _args, opts) {
      if (!opts || !Number.isFinite(opts.xValue)) return;
      const xScale = chart.scales.x;
      const yScale = chart.scales.y;
      if (!xScale || !yScale) return;
      const xPx = xScale.getPixelForValue(opts.xValue);
      if (xPx < xScale.left || xPx > xScale.right) return;

      const ctx = chart.ctx;
      ctx.save();
      ctx.beginPath();
      ctx.setLineDash([5, 5]);
      ctx.lineWidth = 1.5;
      ctx.strokeStyle = opts.color || "rgba(147, 197, 253, 0.85)";
      ctx.moveTo(xPx, yScale.top);
      ctx.lineTo(xPx, yScale.bottom);
      ctx.stroke();

      if (opts.label) {
        ctx.setLineDash([]);
        ctx.font = "600 11px -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif";
        ctx.fillStyle = opts.labelColor || "#dbeafe";
        ctx.textAlign = "center";
        ctx.textBaseline = "bottom";
        ctx.fillText(opts.label, xPx, Math.max(12, yScale.top - 4));
      }
      ctx.restore();
    },
  };

  if (window.Chart) {
    Chart.register(verticalLinePlugin);
  }

  function fmtMstShort(ms) {
    const d = new Date(ms);
    const parts = new Intl.DateTimeFormat("en-US", {
      timeZone: TZ,
      weekday: "short",
      month: "numeric",
      day: "numeric",
      hour: "numeric",
      hour12: true,
    }).formatToParts(d);
    const map = Object.fromEntries(parts.map((p) => [p.type, p.value]));
    const ap = (map.dayPeriod || "").toLowerCase();
    return `${map.weekday} ${map.month}/${map.day} ${map.hour}${ap}`;
  }

  function fmtMstFull(ms) {
    const d = new Date(ms);
    const s = new Intl.DateTimeFormat("en-US", {
      timeZone: TZ,
      weekday: "short",
      month: "short",
      day: "numeric",
      hour: "numeric",
      minute: "2-digit",
      hour12: true,
    }).format(d);
    return `${s} MST`;
  }

  function fmtMstDateOnly(ms) {
    return new Intl.DateTimeFormat("en-US", {
      timeZone: TZ,
      month: "short",
      day: "numeric",
    }).format(new Date(ms));
  }

  function fmtCycleZ(ms) {
    const hh = String(new Date(ms).getUTCHours()).padStart(2, "0");
    return `${hh}Z`;
  }

  function defaultRawLabel(modelKey) {
    return modelKey === "hrrr" ? "Raw HRRR Surface Gust" : "Raw GFS 10m Wind";
  }

  function showError(msg) {
    const el = document.getElementById("error-banner");
    if (!el) return;
    if (msg) {
      el.textContent = msg;
      el.style.display = "block";
    } else {
      el.style.display = "none";
    }
  }

  async function fetchJson(url) {
    const sep = url.includes("?") ? "&" : "?";
    const resp = await fetch(`${url}${sep}t=${Date.now()}`);
    if (!resp.ok) {
      throw new Error(`HTTP ${resp.status} loading ${url}`);
    }
    return resp.json();
  }

  async function loadStationLive(sid) {
    if (!state.liveCache[sid]) {
      state.liveCache[sid] = await fetchJson(`data/${sid}.json`);
    }
    return state.liveCache[sid];
  }

  /**
   * Compute a single locked station-wide Y-axis ceiling across ALL 14-day observations and ALL
   * archived HRRR + GFS runs (`mos`, `q90`, `raw`), rounded cleanly to the next 10 mph increment.
   */
  function computeReplayLockedMaxY(replayData) {
    let maxVal = 35;

    const obs = replayData.obs || [];
    for (let i = 0; i < obs.length; i++) {
      const g = obs[i][1];
      if (Number.isFinite(g) && g > maxVal) maxVal = g;
    }

    const models = replayData.models || {};
    for (const mKey of Object.keys(models)) {
      const initsObj = (models[mKey] && models[mKey].inits) || {};
      for (const initKey of Object.keys(initsObj)) {
        const rows = initsObj[initKey] || [];
        for (let i = 0; i < rows.length; i++) {
          const r = rows[i]; // [leadH, mos, q10, q90, raw]
          if (Number.isFinite(r[1]) && r[1] > maxVal) maxVal = r[1];
          if (Number.isFinite(r[3]) && r[3] > maxVal) maxVal = r[3];
          if (Number.isFinite(r[4]) && r[4] > maxVal) maxVal = r[4];
        }
      }
    }

    // Add a small headroom buffer (5 mph) and round up to the next clean 10 mph ceiling
    return Math.max(40, Math.ceil((maxVal + 5) / 10) * 10);
  }

  async function loadStationReplay(sid) {
    if (!state.replayCache[sid]) {
      const data = await fetchJson(`data/${sid}_replay.json`);
      state.replayCache[sid] = data;
      state.replayLockedMaxYByStation[sid] = computeReplayLockedMaxY(data);
    }
    return state.replayCache[sid];
  }

  function buildCommonChartOptions({ minX, maxX, maxY, lockY = false, vLineOpts, rawLabel }) {
    const yScaleCfg = {
      beginAtZero: true,
      grid: { color: "rgba(148, 163, 184, 0.1)" },
      ticks: {
        color: "#94a3b8",
        font: { size: 11 },
        stepSize: maxY >= 80 ? 10 : undefined,
        callback(val) {
          return `${val}`;
        },
      },
      title: {
        display: true,
        text: "Wind Gust (mph)",
        color: "#94a3b8",
        font: { size: 11, weight: "600" },
      },
    };

    if (lockY) {
      yScaleCfg.min = 0;
      yScaleCfg.max = maxY;
    } else {
      yScaleCfg.suggestedMax = maxY;
    }

    return {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      layout: {
        padding: { top: 18, right: 12, bottom: 4, left: 4 },
      },
      interaction: {
        mode: "nearest",
        axis: "x",
        intersect: false,
      },
      plugins: {
        legend: { display: false },
        verticalLinePlugin: vLineOpts,
        tooltip: {
          backgroundColor: "rgba(10, 17, 32, 0.96)",
          borderColor: "#334e7d",
          borderWidth: 1,
          titleColor: "#f8fafc",
          bodyColor: "#e2e8f0",
          padding: 10,
          callbacks: {
            title(items) {
              if (!items || !items.length) return "";
              return fmtMstFull(items[0].parsed.x);
            },
            label(ctx) {
              const ds = ctx.dataset;
              if (ds._hideInTooltip) return null;
              const y = ctx.parsed.y;
              if (!Number.isFinite(y)) return null;
              if (ds._isMos && ctx.raw && Number.isFinite(ctx.raw.q10) && Number.isFinite(ctx.raw.q90)) {
                return `MOS Gust: ${y.toFixed(1)} mph (PI80: ${ctx.raw.q10.toFixed(1)}–${ctx.raw.q90.toFixed(1)})`;
              }
              if (ds._isRaw) {
                return `${rawLabel}: ${y.toFixed(1)} mph`;
              }
              return `${ds.label}: ${y.toFixed(1)} mph`;
            },
          },
        },
      },
      scales: {
        x: {
          type: "linear",
          min: minX,
          max: maxX,
          grid: { color: "rgba(148, 163, 184, 0.08)" },
          ticks: {
            color: "#94a3b8",
            maxTicksLimit: 9,
            maxRotation: 25,
            minRotation: 18,
            font: { size: 11 },
            callback(val) {
              return fmtMstShort(val);
            },
          },
        },
        y: yScaleCfg,
      },
    };
  }

  function renderLiveView(liveData) {
    const mKey = state.modelKey;
    const mUpper = mKey.toUpperCase();
    const fcPts = (liveData.models && liveData.models[mKey]) || [];
    const obsPts = liveData.subhourly_obs || [];
    const runMeta = (liveData.model_runs && liveData.model_runs[mKey]) || {};
    const rawLabel = runMeta.raw_gust_label || defaultRawLabel(mKey);

    document.getElementById("live-title").textContent = `${liveData.station_id} — ${liveData.name}`;
    document.getElementById("live-meta").textContent =
      `Group: ${liveData.network_group} | Role: ${liveData.station_role} | Elev: ${liveData.elevation_m} m`;
    document.getElementById("live-raw-legend").textContent = rawLabel;

    const initMs = runMeta.run_init_utc ? Date.parse(runMeta.run_init_utc) : null;
    const runLabel = initMs
      ? `${mUpper} ${runMeta.run_cycle_z || fmtCycleZ(initMs)} • ${fmtMstFull(initMs)}`
      : `${mUpper} Run Unavailable`;
    document.getElementById("live-run-pill").textContent = runLabel;

    const bkPill = document.getElementById("live-bufkit-pill");
    if (runMeta.bufkit_matched === true) {
      bkPill.textContent = "BUFKIT Sounding Matched";
      bkPill.style.display = "inline-flex";
    } else if (runMeta.bufkit_matched === false) {
      bkPill.textContent = "BUFKIT Live Fallback";
      bkPill.style.display = "inline-flex";
    } else {
      bkPill.style.display = "none";
    }

    const obsSeries = obsPts
      .map((p) => ({ x: Date.parse(p.timestamp_utc), y: p.obs_gust_mph }))
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));

    const q90Series = [];
    const q10Series = [];
    const mosSeries = [];
    const rawSeries = [];

    for (const pt of fcPts) {
      const x = Date.parse(pt.valid_utc);
      if (!Number.isFinite(x)) continue;
      q90Series.push({ x, y: pt.pred_q90_mph });
      q10Series.push({ x, y: pt.pred_q10_mph });
      mosSeries.push({ x, y: pt.mos_gust_mph, q10: pt.pred_q10_mph, q90: pt.pred_q90_mph });
      rawSeries.push({ x, y: pt.raw_nwp_gust_mph });
    }

    const allX = [...obsSeries.map((p) => p.x), ...mosSeries.map((p) => p.x)];
    const allY = [
      ...obsSeries.map((p) => p.y),
      ...q90Series.map((p) => p.y),
      ...rawSeries.map((p) => p.y),
    ];
    const minX = allX.length ? Math.min(...allX) - HOUR_MS : Date.now() - 24 * HOUR_MS;
    const maxX = allX.length ? Math.max(...allX) + HOUR_MS : Date.now() + 48 * HOUR_MS;
    const maxY = Math.max(35, Math.ceil((allY.length ? Math.max(...allY) : 40) / 10) * 10 + 5);
    const nowMs = obsSeries.length ? obsSeries[obsSeries.length - 1].x : Date.now();

    const canvas = document.getElementById("live-chart");
    if (state.liveChart) {
      state.liveChart.destroy();
    }

    state.liveChart = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        datasets: [
          {
            label: "PI80 Upper",
            data: q90Series,
            borderColor: "rgba(34, 197, 94, 0.0)",
            backgroundColor: "rgba(34, 197, 94, 0.16)",
            pointRadius: 0,
            fill: "+1",
            tension: 0.15,
            order: 4,
            _hideInTooltip: true,
          },
          {
            label: "PI80 Lower",
            data: q10Series,
            borderColor: "rgba(34, 197, 94, 0.0)",
            backgroundColor: "rgba(34, 197, 94, 0.0)",
            pointRadius: 0,
            fill: false,
            tension: 0.15,
            order: 4,
            _hideInTooltip: true,
          },
          {
            label: rawLabel,
            data: rawSeries,
            borderColor: "#38bdf8",
            borderWidth: 1.6,
            borderDash: [5, 4],
            pointRadius: 0,
            fill: false,
            tension: 0.12,
            order: 3,
            _isRaw: true,
          },
          {
            label: "MOS Gust",
            data: mosSeries,
            borderColor: "#22c55e",
            borderWidth: 2.3,
            pointRadius: 0,
            pointHoverRadius: 4,
            fill: false,
            tension: 0.12,
            order: 2,
            _isMos: true,
          },
          {
            label: "Obs Gust",
            type: "scatter",
            data: obsSeries,
            backgroundColor: "#f59e0b",
            borderColor: "#f59e0b",
            pointRadius: 2.6,
            pointHoverRadius: 5,
            order: 1,
          },
        ],
      },
      options: buildCommonChartOptions({
        minX,
        maxX,
        maxY,
        lockY: false,
        rawLabel,
        vLineOpts: {
          xValue: nowMs,
          label: "NOW",
          color: "rgba(226, 232, 240, 0.55)",
          labelColor: "#e2e8f0",
        },
      }),
    });

    const lastObs = obsSeries.length ? obsSeries[obsSeries.length - 1] : null;
    document.getElementById("kpi-latest-obs").textContent = lastObs ? `${lastObs.y.toFixed(1)} mph` : "—";
    document.getElementById("kpi-latest-obs-time").textContent = lastObs ? fmtMstFull(lastObs.x) : "No recent obs";

    let peakMosPt = null;
    let peakRawVal = null;
    for (const pt of mosSeries) {
      if (!peakMosPt || pt.y > peakMosPt.y) peakMosPt = pt;
    }
    for (const pt of rawSeries) {
      if (peakRawVal === null || pt.y > peakRawVal) peakRawVal = pt.y;
    }
    document.getElementById("kpi-peak-label").textContent = `Peak ${mUpper} MOS Gust`;
    document.getElementById("kpi-peak-mos").textContent = peakMosPt ? `${peakMosPt.y.toFixed(1)} mph` : "—";
    document.getElementById("kpi-peak-mos-sub").textContent = peakMosPt
      ? `PI80 up to ${peakMosPt.q90.toFixed(1)} mph • ${fmtMstShort(peakMosPt.x)}`
      : "No forecast points";

    document.getElementById("kpi-run-label").textContent = `Active ${mUpper} Run`;
    document.getElementById("kpi-active-run").textContent = runLabel;
    document.getElementById("kpi-active-run-sub").textContent = runMeta.horizon_hours
      ? `Horizon: 0–${runMeta.horizon_hours}h | Tier: ${runMeta.source_tier || "core"}`
      : "—";

    document.getElementById("kpi-obs-count").textContent = `${obsSeries.length}`;
    document.getElementById("kpi-raw-source-sub").textContent =
      peakRawVal !== null ? `${rawLabel} peak: ${peakRawVal.toFixed(1)} mph` : rawLabel;
  }

  function findPeakObsInfo(obsPairs) {
    if (!obsPairs || !obsPairs.length) return null;
    let bestMs = obsPairs[0][0];
    let bestGust = obsPairs[0][1];
    for (let i = 1; i < obsPairs.length; i++) {
      if (obsPairs[i][1] > bestGust) {
        bestGust = obsPairs[i][1];
        bestMs = obsPairs[i][0];
      }
    }
    return { ms: bestMs, gust: bestGust };
  }

  function findPeakObsInitIndex(initsMs, obsPairs) {
    const peak = findPeakObsInfo(obsPairs);
    if (!peak || !initsMs.length) return Math.max(0, initsMs.length - 1);

    // Target an archived init ~21h (18-24h sweet spot) before the peak observed gust
    const targetInitMs = peak.ms - 21 * HOUR_MS;
    let bestIdx = -1;
    let bestDist = Infinity;

    for (let i = 0; i < initsMs.length; i++) {
      const leadBeforePeakH = (peak.ms - initsMs[i]) / HOUR_MS;
      if (leadBeforePeakH >= 6 && leadBeforePeakH <= 42) {
        const dist = Math.abs(initsMs[i] - targetInitMs);
        if (dist < bestDist) {
          bestDist = dist;
          bestIdx = i;
        }
      }
    }

    if (bestIdx >= 0) return bestIdx;

    for (let i = initsMs.length - 1; i >= 0; i--) {
      if (initsMs[i] <= peak.ms) return i;
    }
    return 0;
  }

  function populateReplayControls(replayData) {
    const mBlock = (replayData.models && replayData.models[state.modelKey]) || {};
    const initsObj = mBlock.inits || {};
    const initsMs = Object.keys(initsObj)
      .map((k) => Number(k))
      .filter((v) => Number.isFinite(v))
      .sort((a, b) => a - b);

    state.replayInits = initsMs;

    const spanPill = document.getElementById("replay-span-pill");
    const peakNote = document.getElementById("replay-peak-note");
    const yScalePill = document.getElementById("replay-yscale-pill");
    const slider = document.getElementById("replay-slider");
    const select = document.getElementById("replay-select");
    const prevBtn = document.getElementById("replay-prev");
    const nextBtn = document.getElementById("replay-next");
    const peakBtn = document.getElementById("replay-peak-btn");
    const latestBtn = document.getElementById("replay-latest-btn");

    select.innerHTML = "";

    const lockedMaxY = state.replayLockedMaxYByStation[state.stationId] || computeReplayLockedMaxY(replayData);
    state.replayLockedMaxYByStation[state.stationId] = lockedMaxY;

    if (!initsMs.length) {
      spanPill.textContent = "0 archived runs";
      peakNote.style.display = "none";
      yScalePill.style.display = "none";
      slider.min = "0";
      slider.max = "0";
      slider.value = "0";
      prevBtn.disabled = true;
      nextBtn.disabled = true;
      peakBtn.disabled = true;
      latestBtn.disabled = true;
      state.replayIdx = 0;
      renderReplayChart(replayData);
      return;
    }

    const firstMs = initsMs[0];
    const lastMs = initsMs[initsMs.length - 1];
    spanPill.textContent = `${initsMs.length} runs • ${fmtMstDateOnly(firstMs)} – ${fmtMstDateOnly(lastMs)} MST`;

    yScalePill.textContent = `Y-Axis Locked: 0–${lockedMaxY} mph`;
    yScalePill.style.display = "inline-flex";

    const peakInfo = findPeakObsInfo(replayData.obs || []);
    if (peakInfo) {
      peakNote.textContent = `14d Peak Obs: ${peakInfo.gust.toFixed(1)} mph (${fmtMstShort(peakInfo.ms)})`;
      peakNote.style.display = "inline-flex";
    } else {
      peakNote.style.display = "none";
    }

    initsMs.forEach((ms, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent = `${fmtMstFull(ms)} (${fmtCycleZ(ms)})`;
      select.appendChild(opt);
    });

    slider.min = "0";
    slider.max = String(initsMs.length - 1);
    peakBtn.disabled = !peakInfo;
    latestBtn.disabled = false;

    const defaultTarget = lastMs - 24 * HOUR_MS;
    let defIdx = initsMs.length - 1;
    for (let i = initsMs.length - 1; i >= 0; i--) {
      if (initsMs[i] <= defaultTarget) {
        defIdx = i;
        break;
      }
    }
    state.replayIdx = defIdx;
    syncReplayUIAndRender(replayData);
  }

  function syncReplayUIAndRender(replayData) {
    const n = state.replayInits.length;
    if (n > 0) {
      state.replayIdx = Math.max(0, Math.min(state.replayIdx, n - 1));
    } else {
      state.replayIdx = 0;
    }
    document.getElementById("replay-slider").value = String(state.replayIdx);
    document.getElementById("replay-select").value = String(state.replayIdx);
    document.getElementById("replay-prev").disabled = state.replayIdx <= 0;
    document.getElementById("replay-next").disabled = state.replayIdx >= n - 1;
    renderReplayChart(replayData);
  }

  function renderReplayChart(replayData) {
    const mKey = state.modelKey;
    const mBlock = (replayData.models && replayData.models[mKey]) || {};
    const rawLabel = mBlock.raw_gust_label || defaultRawLabel(mKey);
    const horizonH = Number(mBlock.horizon_hours || (mKey === "hrrr" ? 48 : 120));
    document.getElementById("replay-raw-legend").textContent = rawLabel;

    const canvas = document.getElementById("replay-chart");
    if (state.replayChart) {
      state.replayChart.destroy();
      state.replayChart = null;
    }

    if (!state.replayInits.length) {
      document.getElementById("rkpi-init").textContent = "—";
      document.getElementById("rkpi-horizon").textContent = "No archived runs available";
      document.getElementById("rkpi-mae").textContent = "—";
      document.getElementById("rkpi-bias").textContent = "—";
      document.getElementById("rkpi-pi80").textContent = "—";
      document.getElementById("rkpi-verif-n").textContent = "—";
      document.getElementById("rkpi-peaks").textContent = "—";
      document.getElementById("rkpi-raw-peak").textContent = "—";
      document.getElementById("replay-status-note").textContent =
        `No archived ${mKey.toUpperCase()} replay cycles found for ${state.stationId}.`;
      return;
    }

    const initMs = state.replayInits[state.replayIdx];
    const rows = (mBlock.inits && mBlock.inits[String(initMs)]) || [];
    const obsAll = replayData.obs || [];

    const winStartMs = initMs - 12 * HOUR_MS;
    const maxLeadH = rows.length ? rows[rows.length - 1][0] : horizonH;
    const winEndMs = initMs + Math.max(horizonH, maxLeadH) * HOUR_MS;

    const obsSeries = [];
    for (let i = 0; i < obsAll.length; i++) {
      const t = obsAll[i][0];
      if (t >= winStartMs && t <= winEndMs) {
        obsSeries.push({ x: t, y: obsAll[i][1] });
      }
    }

    const q90Series = [];
    const q10Series = [];
    const mosSeries = [];
    const rawSeries = [];
    const fcByHour = new Map();

    for (const r of rows) {
      const [leadH, mos, q10, q90, raw] = r;
      const x = initMs + leadH * HOUR_MS;
      q90Series.push({ x, y: q90 });
      q10Series.push({ x, y: q10 });
      mosSeries.push({ x, y: mos, q10, q90 });
      rawSeries.push({ x, y: raw });
      if (leadH >= 1) {
        fcByHour.set(Math.floor(x / HOUR_MS), { mos, q10, q90, raw });
      }
    }

    let sumAbsMos = 0;
    let sumAbsRaw = 0;
    let sumBiasMos = 0;
    let inPi80 = 0;
    let verifN = 0;
    let peakVerifObs = null;

    for (const p of obsSeries) {
      if (p.x < initMs + HOUR_MS) continue;
      const hrKey = Math.floor(p.x / HOUR_MS);
      const fc = fcByHour.get(hrKey);
      if (!fc) continue;
      verifN += 1;
      sumAbsMos += Math.abs(fc.mos - p.y);
      sumAbsRaw += Math.abs(fc.raw - p.y);
      sumBiasMos += fc.mos - p.y;
      if (p.y >= fc.q10 && p.y <= fc.q90) inPi80 += 1;
      if (peakVerifObs === null || p.y > peakVerifObs) peakVerifObs = p.y;
    }

    const peakMos = mosSeries.length ? Math.max(...mosSeries.map((p) => p.y)) : null;
    const peakRaw = rawSeries.length ? Math.max(...rawSeries.map((p) => p.y)) : null;

    // Locked station-wide vertical ceiling (hard min=0, max=lockedMaxY across all 55 runs & models)
    const lockedMaxY = state.replayLockedMaxYByStation[state.stationId] || computeReplayLockedMaxY(replayData);

    state.replayChart = new Chart(canvas.getContext("2d"), {
      type: "line",
      data: {
        datasets: [
          {
            label: "PI80 Upper",
            data: q90Series,
            borderColor: "rgba(34, 197, 94, 0.0)",
            backgroundColor: "rgba(34, 197, 94, 0.16)",
            pointRadius: 0,
            fill: "+1",
            tension: 0.15,
            order: 4,
            _hideInTooltip: true,
          },
          {
            label: "PI80 Lower",
            data: q10Series,
            borderColor: "rgba(34, 197, 94, 0.0)",
            backgroundColor: "rgba(34, 197, 94, 0.0)",
            pointRadius: 0,
            fill: false,
            tension: 0.15,
            order: 4,
            _hideInTooltip: true,
          },
          {
            label: rawLabel,
            data: rawSeries,
            borderColor: "#38bdf8",
            borderWidth: 1.6,
            borderDash: [5, 4],
            pointRadius: 0,
            fill: false,
            tension: 0.12,
            order: 3,
            _isRaw: true,
          },
          {
            label: "MOS Gust",
            data: mosSeries,
            borderColor: "#22c55e",
            borderWidth: 2.3,
            pointRadius: 0,
            pointHoverRadius: 4,
            fill: false,
            tension: 0.12,
            order: 2,
            _isMos: true,
          },
          {
            label: "Obs Gust",
            type: "scatter",
            data: obsSeries,
            backgroundColor: "#f59e0b",
            borderColor: "#f59e0b",
            pointRadius: 2.6,
            pointHoverRadius: 5,
            order: 1,
          },
        ],
      },
      options: buildCommonChartOptions({
        minX: winStartMs,
        maxX: winEndMs,
        maxY: lockedMaxY,
        lockY: true,
        rawLabel,
        vLineOpts: {
          xValue: initMs,
          label: `INIT ${fmtCycleZ(initMs)}`,
          color: "rgba(147, 197, 253, 0.85)",
          labelColor: "#bfdbfe",
        },
      }),
    });

    document.getElementById("rkpi-init").textContent = `${fmtMstShort(initMs)} (${fmtCycleZ(initMs)})`;
    document.getElementById("rkpi-horizon").textContent =
      `${mKey.toUpperCase()} • ${rows.length} hourly steps (0–${maxLeadH}h)`;

    if (verifN > 0) {
      const mosMae = sumAbsMos / verifN;
      const rawMae = sumAbsRaw / verifN;
      const bias = sumBiasMos / verifN;
      const covPct = (100 * inPi80) / verifN;
      const sign = bias >= 0 ? "+" : "";
      document.getElementById("rkpi-mae").textContent = `${mosMae.toFixed(1)} vs ${rawMae.toFixed(1)} mph`;
      document.getElementById("rkpi-bias").textContent = `MOS Bias: ${sign}${bias.toFixed(1)} mph`;
      document.getElementById("rkpi-pi80").textContent = `${covPct.toFixed(1)}%`;
      document.getElementById("rkpi-verif-n").textContent = `${inPi80}/${verifN} verifying obs inside PI80`;
    } else {
      document.getElementById("rkpi-mae").textContent = "Pending obs";
      document.getElementById("rkpi-bias").textContent = "Forecast still in the future";
      document.getElementById("rkpi-pi80").textContent = "—";
      document.getElementById("rkpi-verif-n").textContent = "0 verifying obs yet";
    }

    document.getElementById("rkpi-peaks").textContent =
      `${peakVerifObs !== null ? peakVerifObs.toFixed(1) : "—"} vs ${peakMos !== null ? peakMos.toFixed(1) : "—"} mph`;
    document.getElementById("rkpi-raw-peak").textContent =
      peakRaw !== null ? `${rawLabel} peak: ${peakRaw.toFixed(1)} mph` : "—";
    document.getElementById("replay-status-note").textContent =
      `Showing archived run ${state.replayIdx + 1} of ${state.replayInits.length} for ${state.stationId} (${mKey.toUpperCase()}) • Y-axis locked 0–${lockedMaxY} mph.`;
  }

  async function refreshActiveStation() {
    showError(null);
    try {
      const [liveData, replayData] = await Promise.all([
        loadStationLive(state.stationId),
        loadStationReplay(state.stationId),
      ]);
      renderLiveView(liveData);
      populateReplayControls(replayData);
    } catch (err) {
      showError(`Failed to load dashboard data for ${state.stationId}: ${err.message}`);
    }
  }

  function renderStationButtons(stations) {
    const host = document.getElementById("station-buttons");
    host.innerHTML = "";
    for (const st of stations) {
      const btn = document.createElement("button");
      btn.className = `seg-btn${st.station_id === state.stationId ? " active" : ""}`;
      btn.dataset.sid = st.station_id;
      btn.textContent = st.station_id;
      btn.title = `${st.name} (${st.elevation_m} m)`;
      btn.addEventListener("click", () => {
        if (state.stationId === st.station_id) return;
        state.stationId = st.station_id;
        host.querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.sid === state.stationId);
        });
        refreshActiveStation();
      });
      host.appendChild(btn);
    }
  }

  function bindControls() {
    const modelHost = document.getElementById("model-buttons");
    modelHost.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const nextModel = btn.dataset.model;
        if (!nextModel || nextModel === state.modelKey) return;
        state.modelKey = nextModel;
        modelHost.querySelectorAll(".seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.model === state.modelKey);
        });
        refreshActiveStation();
      });
    });

    document.getElementById("replay-slider").addEventListener("input", (e) => {
      const rep = state.replayCache[state.stationId];
      if (!rep) return;
      state.replayIdx = Number(e.target.value);
      syncReplayUIAndRender(rep);
    });

    document.getElementById("replay-select").addEventListener("change", (e) => {
      const rep = state.replayCache[state.stationId];
      if (!rep) return;
      state.replayIdx = Number(e.target.value);
      syncReplayUIAndRender(rep);
    });

    document.getElementById("replay-prev").addEventListener("click", () => {
      const rep = state.replayCache[state.stationId];
      if (!rep) return;
      state.replayIdx = Math.max(0, state.replayIdx - 1);
      syncReplayUIAndRender(rep);
    });

    document.getElementById("replay-next").addEventListener("click", () => {
      const rep = state.replayCache[state.stationId];
      if (!rep) return;
      state.replayIdx = Math.min(state.replayInits.length - 1, state.replayIdx + 1);
      syncReplayUIAndRender(rep);
    });

    document.getElementById("replay-peak-btn").addEventListener("click", () => {
      const rep = state.replayCache[state.stationId];
      if (!rep) return;
      state.replayIdx = findPeakObsInitIndex(state.replayInits, rep.obs || []);
      syncReplayUIAndRender(rep);
    });

    document.getElementById("replay-latest-btn").addEventListener("click", () => {
      const rep = state.replayCache[state.stationId];
      if (!rep || !state.replayInits.length) return;
      state.replayIdx = state.replayInits.length - 1;
      syncReplayUIAndRender(rep);
    });
  }

  async function init() {
    bindControls();
    try {
      const idx = await fetchJson("data/stations_index.json");
      state.index = idx;

      const stations = idx.stations || [];
      if (stations.length) {
        const hasAsbtp = stations.some((s) => s.station_id === "ASBTP");
        state.stationId = hasAsbtp ? "ASBTP" : stations[0].station_id;
      }
      if (idx.default_model_key) {
        state.modelKey = idx.default_model_key;
        document.querySelectorAll("#model-buttons .seg-btn").forEach((b) => {
          b.classList.toggle("active", b.dataset.model === state.modelKey);
        });
      }

      const updStr = idx.model_updated_utc ? fmtMstFull(Date.parse(idx.model_updated_utc)) : "—";
      document.getElementById("updated-subtitle").textContent =
        `NOAA AWS Zarr + KFLG BUFKIT Vertical Physics • Last Updated: ${updStr}`;

      renderStationButtons(stations);
      await refreshActiveStation();
    } catch (err) {
      showError(`Could not load stations_index.json: ${err.message}`);
    }
  }

  document.addEventListener("DOMContentLoaded", init);
})();