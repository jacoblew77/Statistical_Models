const MST_OFFSET_MS = -7 * 3600 * 1000;
const HOUR_MS = 3600 * 1000;
const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
const MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];

const state = {
  stations: [],
  activeId: null,
  activeModel: "hrrr",
  replayOpen: false,
  replayInitMs: null,
  filterText: "",
  currentLive: null,
  replayCache: {},
  globalRunMeta: {}
};

const tooltip = document.getElementById("tooltip");

function pad2(n) {
  return String(n).padStart(2, "0");
}

function toMstParts(ms) {
  const d = new Date(ms + MST_OFFSET_MS);
  const h24 = d.getUTCHours();
  const ampm = h24 >= 12 ? "PM" : "AM";
  const h12 = h24 % 12 === 0 ? 12 : h24 % 12;
  return {
    yr: d.getUTCFullYear(),
    dow: DAYS[d.getUTCDay()],
    mon: MONTHS[d.getUTCMonth()],
    m: pad2(d.getUTCMonth() + 1),
    day: d.getUTCDate(),
    dd: pad2(d.getUTCDate()),
    h24,
    h12,
    min: pad2(d.getUTCMinutes()),
    ampm
  };
}

function fmtMstFull(ms) {
  if (ms == null || Number.isNaN(ms)) return "—";
  const p = toMstParts(ms);
  return `${p.dow} ${p.mon} ${p.day}, ${p.h12}:${p.min} ${p.ampm} MST`;
}

function fmtMstAxis(ms) {
  const p = toMstParts(ms);
  return `${p.dow} ${p.m}/${p.dd} ${p.h12}${p.ampm.toLowerCase()}`;
}

function toMstDateString(ms) {
  const p = toMstParts(ms);
  return `${p.yr}-${p.m}-${p.dd}`;
}

function parseIsoMs(s) {
  if (!s) return NaN;
  const t = new Date(s).getTime();
  return Number.isNaN(t) ? NaN : t;
}

function getActiveRunInfo() {
  const metaMap = (state.currentLive && state.currentLive.model_runs) || state.globalRunMeta || {};
  return metaMap[state.activeModel] || null;
}

function fmtActiveRunLabel(leadHours = null) {
  const info = getActiveRunInfo();
  const mLabel = state.activeModel.toUpperCase();
  if (info && info.run_init_utc) {
    const initMs = parseIsoMs(info.run_init_utc);
    const cyc = info.run_cycle_z || `${pad2(new Date(initMs).getUTCHours())}Z`;
    const leadSuffix = leadHours != null ? ` (+${leadHours}h)` : "";
    return `${mLabel} ${cyc} • ${fmtMstFull(initMs)}${leadSuffix}`;
  }
  return `${mLabel} (Run time unavailable)`;
}

function updateLabels() {
  document.getElementById("run-init-badge").textContent = fmtActiveRunLabel();
  const horizonTxt = state.activeModel === "gfs" ? "5-day (120h) GFS" : "48h HRRR";
  document.getElementById("replay-subtitle").textContent =
    `Pick an archived initialization cycle (MST) to compare its true ${horizonTxt} trajectory vs. observed gusts`;
}

function getForecastForModel(payload, modelKey) {
  if (!payload || !payload.models) return [];
  const arr = payload.models[modelKey];
  return Array.isArray(arr) ? arr : [];
}

function getReplayInitsList(replayPayload, modelKey) {
  const m = replayPayload && replayPayload.models && replayPayload.models[modelKey];
  if (!m || !m.inits) return [];
  return Object.keys(m.inits).map(Number).filter(Number.isFinite).sort((a, b) => a - b);
}

function findNearestInitMs(inits, targetMs) {
  if (!inits.length) return null;
  let best = inits[0];
  let bestDiff = Math.abs(best - targetMs);
  for (let i = 1; i < inits.length; i++) {
    const d = Math.abs(inits[i] - targetMs);
    if (d < bestDiff) {
      best = inits[i];
      bestDiff = d;
    }
  }
  return best;
}

function renderStationList() {
  const box = document.getElementById("station-list");
  const q = state.filterText.trim().toLowerCase();
  const filtered = state.stations.filter(s =>
    !q ||
    s.station_id.toLowerCase().includes(q) ||
    (s.name || "").toLowerCase().includes(q) ||
    (s.network_group || "").toLowerCase().includes(q)
  );
  box.innerHTML = "";
  for (const st of filtered) {
    const btn = document.createElement("button");
    btn.className = `st-btn ${st.station_id === state.activeId ? "active" : ""}`;
    const peak = st.peak_forecast_gust_mph != null ? `${st.peak_forecast_gust_mph} mph` : "—";
    btn.innerHTML = `
      <div>
        <div><strong>${st.station_id}</strong> <span class="st-meta">${st.network_group}</span></div>
        <div class="st-meta">${st.name || ""}</div>
      </div>
      <div style="text-align:right;font-size:0.8rem;">
        <div>Peak: <strong>${peak}</strong></div>
        <div class="st-meta">${Math.round(st.elevation_m || 0)}m</div>
      </div>
    `;
    btn.onclick = () => selectStation(st.station_id);
    box.appendChild(btn);
  }
}

function nearestByTime(arr, targetT, maxDiffMs = Infinity) {
  if (!arr.length) return null;
  let lo = 0;
  let hi = arr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (arr[mid].t < targetT) lo = mid + 1;
    else hi = mid;
  }
  let best = arr[lo];
  if (lo > 0 && Math.abs(arr[lo - 1].t - targetT) < Math.abs(best.t - targetT)) {
    best = arr[lo - 1];
  }
  return Math.abs(best.t - targetT) <= maxDiffMs ? best : null;
}

function clientToSvgX(svg, clientX, clientY) {
  const ctm = svg.getScreenCTM();
  if (!ctm) return 0;
  const pt = svg.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  return pt.matrixTransform(ctm.inverse()).x;
}

function computePostInitMetrics(obsPts, fcPts, minPostT) {
  if (!obsPts.length || !fcPts.length) return null;
  let mosErr = 0;
  let rawErr = 0;
  let inBand = 0;
  let n = 0;
  let peakObs = 0;
  for (const o of obsPts) {
    if (o.t < minPostT) continue;
    if (o.obs > peakObs) peakObs = o.obs;
    const fc = nearestByTime(fcPts, o.t, 45 * 60 * 1000);
    if (!fc || fc.t < minPostT || fc.mos == null) continue;
    mosErr += Math.abs(fc.mos - o.obs);
    if (fc.raw != null) rawErr += Math.abs(fc.raw - o.obs);
    if (fc.q10 != null && fc.q90 != null && o.obs >= fc.q10 && o.obs <= fc.q90) inBand += 1;
    n += 1;
  }
  if (!n) return null;
  return {
    n,
    mosMae: (mosErr / n).toFixed(2),
    rawMae: (rawErr / n).toFixed(2),
    pi80Cov: ((inBand / n) * 100).toFixed(1),
    peakObs: peakObs.toFixed(1)
  };
}

function renderChart(svgId, { obs, fc, minT, maxT, replayInitMs = null }) {
  const svg = document.getElementById(svgId);
  svg.innerHTML = "";

  const allVals = [
    ...obs.map(d => d.obs),
    ...fc.flatMap(d => [d.mos, d.q10, d.q90, d.raw])
  ].filter(v => v != null && !Number.isNaN(v));

  if (minT == null || maxT == null || !allVals.length) {
    svg.innerHTML = `<text x="490" y="205" fill="#94a3b8" text-anchor="middle">No observation or forecast data available for this window</text>`;
    return;
  }

  const W = 980;
  const H = 410;
  const pad = { l: 52, r: 24, t: 26, b: 68 };
  const plotW = W - pad.l - pad.r;
  const plotH = H - pad.t - pad.b;

  const spanT = Math.max(1, maxT - minT);
  const minV = 0;
  const maxV = Math.max(25, Math.ceil(Math.max(...allVals) / 5) * 5 + 5);

  const xScale = t => pad.l + ((t - minT) / spanT) * plotW;
  const yScale = v => pad.t + plotH - ((v - minV) / (maxV - minV)) * plotH;

  let html = "";

  // Horizontal mph gridlines
  for (let g = 0; g <= maxV; g += 10) {
    const y = yScale(g);
    html += `<line x1="${pad.l}" y1="${y}" x2="${W - pad.r}" y2="${y}" stroke="#1e293b" stroke-width="1" />`;
    html += `<text x="${pad.l - 8}" y="${y + 4}" fill="#94a3b8" font-size="11" text-anchor="end">${g}</text>`;
  }

  // X-axis MST tick labels with Day of Week
  const tickCount = 7;
  for (let i = 0; i <= tickCount; i++) {
    const tt = minT + (spanT * i) / tickCount;
    const xx = xScale(tt);
    html += `<line x1="${xx.toFixed(1)}" y1="${pad.t}" x2="${xx.toFixed(1)}" y2="${H - pad.b}" stroke="#172033" stroke-width="1" />`;
    const lbl = fmtMstAxis(tt);
    html += `<text x="${xx.toFixed(1)}" y="${H - pad.b + 18}" fill="#94a3b8" font-size="10" text-anchor="middle" transform="rotate(20 ${xx.toFixed(1)} ${H - pad.b + 18})">${lbl}</text>`;
  }

  // Archived INIT marker line in Replay mode
  if (replayInitMs != null && replayInitMs >= minT && replayInitMs <= maxT) {
    const ix = xScale(replayInitMs).toFixed(1);
    const utcHr = pad2(new Date(replayInitMs).getUTCHours());
    html += `<line x1="${ix}" y1="${pad.t}" x2="${ix}" y2="${H - pad.b}" stroke="#93c5fd" stroke-width="1.5" stroke-dasharray="4 3" />`;
    html += `<text x="${ix}" y="${pad.t - 8}" fill="#93c5fd" font-size="10" font-weight="700" text-anchor="middle">INIT ${utcHr}Z</text>`;
  }

  // "NOW" vertical indicator on Live chart only
  if (replayInitMs == null) {
    const nowMs = Date.now();
    if (nowMs >= minT && nowMs <= maxT) {
      const nx = xScale(nowMs).toFixed(1);
      html += `<line x1="${nx}" y1="${pad.t}" x2="${nx}" y2="${H - pad.b}" stroke="#f8fafc" stroke-width="1.2" stroke-dasharray="4 3" opacity="0.55" />`;
      html += `<text x="${nx}" y="${pad.t - 8}" fill="#e2e8f0" font-size="10" font-weight="700" text-anchor="middle">NOW</text>`;
    }
  }

  // Shaded PI80 confidence band (split across any >3h gaps)
  const validBand = fc.filter(d => d.q10 != null && d.q90 != null);
  if (validBand.length > 1) {
    const segs = [];
    let cur = [validBand[0]];
    for (let i = 1; i < validBand.length; i++) {
      if (validBand[i].t - validBand[i - 1].t > 3.5 * HOUR_MS) {
        segs.push(cur);
        cur = [validBand[i]];
      } else {
        cur.push(validBand[i]);
      }
    }
    segs.push(cur);
    for (const seg of segs) {
      if (seg.length < 2) continue;
      const upper = seg.map(d => `${xScale(d.t).toFixed(1)},${yScale(d.q90).toFixed(1)}`).join(" ");
      const lower = [...seg].reverse().map(d => `${xScale(d.t).toFixed(1)},${yScale(d.q10).toFixed(1)}`).join(" ");
      html += `<polygon points="${upper} ${lower}" fill="rgba(34, 197, 94, 0.17)" />`;
    }
  }

  // Raw NWP gust line
  const validRaw = fc.filter(d => d.raw != null);
  if (validRaw.length > 1) {
    let rawPath = "";
    for (let i = 0; i < validRaw.length; i++) {
      const cmd = (i === 0 || validRaw[i].t - validRaw[i - 1].t > 3.5 * HOUR_MS) ? "M" : "L";
      rawPath += `${cmd}${xScale(validRaw[i].t).toFixed(1)},${yScale(validRaw[i].raw).toFixed(1)} `;
    }
    html += `<path d="${rawPath}" fill="none" stroke="#38bdf8" stroke-width="1.7" stroke-dasharray="5 3" opacity="0.88" />`;
  }

  // MOS forecast line
  const validFc = fc.filter(d => d.mos != null);
  if (validFc.length > 1) {
    let mosPath = "";
    for (let i = 0; i < validFc.length; i++) {
      const cmd = (i === 0 || validFc[i].t - validFc[i - 1].t > 3.5 * HOUR_MS) ? "M" : "L";
      mosPath += `${cmd}${xScale(validFc[i].t).toFixed(1)},${yScale(validFc[i].mos).toFixed(1)} `;
    }
    html += `<path d="${mosPath}" fill="none" stroke="#22c55e" stroke-width="2.3" />`;
  }

  // Sub-hourly observation gust dots
  for (const d of obs) {
    html += `<circle cx="${xScale(d.t).toFixed(1)}" cy="${yScale(d.obs).toFixed(1)}" r="2.4" fill="#f59e0b" opacity="0.9" />`;
  }

  // Pixel-accurate interactive crosshair layer
  html += `
    <g class="hover-layer" style="display:none;pointer-events:none;">
      <line class="hover-line" x1="0" y1="${pad.t}" x2="0" y2="${H - pad.b}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="3 3" />
      <circle class="hover-mos" r="5" fill="#22c55e" stroke="#0f172a" stroke-width="2" />
      <circle class="hover-raw" r="4" fill="#38bdf8" stroke="#0f172a" stroke-width="1.5" />
      <circle class="hover-obs" r="5" fill="#f59e0b" stroke="#0f172a" stroke-width="2" />
    </g>
    <rect class="hover-capture" x="${pad.l}" y="${pad.t}" width="${plotW}" height="${plotH}" fill="transparent" style="cursor:crosshair;" />
  `;

  svg.innerHTML = html;

  const capture = svg.querySelector(".hover-capture");
  const hoverLayer = svg.querySelector(".hover-layer");
  const hoverLine = svg.querySelector(".hover-line");
  const hoverMos = svg.querySelector(".hover-mos");
  const hoverRaw = svg.querySelector(".hover-raw");
  const hoverObs = svg.querySelector(".hover-obs");

  capture.addEventListener("mousemove", evt => {
    const svgX = clientToSvgX(svg, evt.clientX, evt.clientY);
    const clampedX = Math.max(pad.l, Math.min(W - pad.r, svgX));
    const cursorT = minT + ((clampedX - pad.l) / plotW) * spanT;

    const nearFc = nearestByTime(fc, cursorT, 2 * HOUR_MS);
    const nearObs = nearestByTime(obs, cursorT, 45 * 60 * 1000);

    if (!nearFc && !nearObs) {
      hoverLayer.style.display = "none";
      tooltip.style.display = "none";
      return;
    }

    const snapT = nearFc ? nearFc.t : nearObs.t;
    const sx = xScale(snapT);
    hoverLayer.style.display = "block";
    hoverLine.setAttribute("x1", sx.toFixed(1));
    hoverLine.setAttribute("x2", sx.toFixed(1));

    if (nearFc && nearFc.mos != null) {
      hoverMos.style.display = "block";
      hoverMos.setAttribute("cx", xScale(nearFc.t).toFixed(1));
      hoverMos.setAttribute("cy", yScale(nearFc.mos).toFixed(1));
    } else {
      hoverMos.style.display = "none";
    }

    if (nearFc && nearFc.raw != null) {
      hoverRaw.style.display = "block";
      hoverRaw.setAttribute("cx", xScale(nearFc.t).toFixed(1));
      hoverRaw.setAttribute("cy", yScale(nearFc.raw).toFixed(1));
    } else {
      hoverRaw.style.display = "none";
    }

    if (nearObs && nearObs.obs != null) {
      hoverObs.style.display = "block";
      hoverObs.setAttribute("cx", xScale(nearObs.t).toFixed(1));
      hoverObs.setAttribute("cy", yScale(nearObs.obs).toFixed(1));
    } else {
      hoverObs.style.display = "none";
    }

    let runLabel;
    if (replayInitMs != null) {
      const leadH = nearFc && nearFc.lead != null
        ? nearFc.lead
        : Math.round((snapT - replayInitMs) / HOUR_MS);
      const utcHr = pad2(new Date(replayInitMs).getUTCHours());
      const leadStr = leadH >= 0 ? `+${leadH}h` : `${leadH}h`;
      runLabel = `${state.activeModel.toUpperCase()} ${utcHr}Z • ${fmtMstFull(replayInitMs)} (${leadStr})`;
    } else {
      runLabel = fmtActiveRunLabel(nearFc ? nearFc.lead : null);
    }

    const lines = [`<strong>${fmtMstFull(snapT)}</strong>`];
    if (nearFc) {
      lines.push(`<span style="color:#93c5fd">Model Run:</span> <b>${runLabel}</b>`);
      lines.push(`<span style="color:#4ade80">MOS Gust:</span> <b>${nearFc.mos} mph</b>`);
      if (nearFc.q10 != null && nearFc.q90 != null) {
        lines.push(`<span style="color:#86efac">PI80 Band:</span> <b>${nearFc.q10} – ${nearFc.q90} mph</b>`);
      }
      if (nearFc.raw != null) {
        lines.push(`<span style="color:#38bdf8">Raw ${state.activeModel.toUpperCase()}:</span> <b>${nearFc.raw} mph</b>`);
      }
    }
    if (nearObs) {
      lines.push(`<span style="color:#fbbf24">Obs Gust:</span> <b>${nearObs.obs} mph</b>`);
    }

    tooltip.innerHTML = lines.join("<br/>");
    tooltip.style.display = "block";
    const tipW = tooltip.offsetWidth || 250;
    const tipH = tooltip.offsetHeight || 135;
    const left = (evt.clientX + 16 + tipW > window.innerWidth)
      ? Math.max(8, evt.clientX - tipW - 14)
      : evt.clientX + 16;
    const top = Math.min(window.innerHeight - tipH - 10, Math.max(8, evt.clientY + 12));
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  });

  capture.addEventListener("mouseleave", () => {
    hoverLayer.style.display = "none";
    tooltip.style.display = "none";
  });
}

function drawLiveSection() {
  const p = state.currentLive;
  if (!p) return;

  const obs = (p.subhourly_obs || []).map(d => ({
    t: parseIsoMs(d.timestamp_utc),
    obs: d.obs_gust_mph,
    spd: d.wind_speed_mph
  })).filter(d => !Number.isNaN(d.t) && d.obs != null).sort((a, b) => a.t - b.t);

  const fc = getForecastForModel(p, state.activeModel).map(d => ({
    t: parseIsoMs(d.valid_utc || d.hour_utc),
    lead: d.lead_hours,
    mos: d.mos_gust_mph,
    q10: d.pred_q10_mph,
    q90: d.pred_q90_mph,
    raw: d.raw_nwp_gust_mph
  })).filter(d => !Number.isNaN(d.t)).sort((a, b) => a.t - b.t);

  const allT = [...obs.map(d => d.t), ...fc.map(d => d.t)];
  renderChart("live-chart", {
    obs,
    fc,
    minT: allT.length ? Math.min(...allT) : null,
    maxT: allT.length ? Math.max(...allT) : null,
    replayInitMs: null
  });

  const lastObs = obs.length ? obs[obs.length - 1] : null;
  const peakFc = fc.length ? Math.max(...fc.map(x => x.mos ?? 0)) : null;
  document.getElementById("live-stats").innerHTML = `
    <div class="stat"><div class="k">Latest Obs Gust</div><div class="v">${lastObs ? lastObs.obs + " mph" : "—"}</div></div>
    <div class="stat"><div class="k">Peak ${state.activeModel.toUpperCase()} MOS Gust</div><div class="v">${peakFc != null ? peakFc.toFixed(1) + " mph" : "—"}</div></div>
    <div class="stat"><div class="k">Active ${state.activeModel.toUpperCase()} Run</div><div class="v" style="font-size:0.86rem;">${fmtActiveRunLabel()}</div></div>
    <div class="stat"><div class="k">Recent Obs Points (36h)</div><div class="v">${obs.length}</div></div>
  `;
}

function syncReplayControls(inits) {
  const dateInp = document.getElementById("replay-date-input");
  const cycSel = document.getElementById("replay-cycle-select");
  if (!inits.length) {
    dateInp.disabled = true;
    cycSel.disabled = true;
    return;
  }
  dateInp.disabled = false;
  cycSel.disabled = false;
  dateInp.min = toMstDateString(inits[0]);
  dateInp.max = toMstDateString(inits[inits.length - 1]);

  if (state.replayInitMs == null) {
    const target = inits[inits.length - 1] - 48 * HOUR_MS;
    state.replayInitMs = findNearestInitMs(inits, target);
  } else {
    state.replayInitMs = findNearestInitMs(inits, state.replayInitMs);
  }

  const idx = inits.indexOf(state.replayInitMs);
  const p = toMstParts(state.replayInitMs);
  dateInp.value = toMstDateString(state.replayInitMs);
  cycSel.value = String(p.h24);

  document.getElementById("replay-back-24h").disabled = idx <= 0;
  document.getElementById("replay-back-6h").disabled = idx <= 0;
  document.getElementById("replay-fwd-6h").disabled = idx >= inits.length - 1;
  document.getElementById("replay-fwd-24h").disabled = idx >= inits.length - 1;
}

function drawReplaySection() {
  if (!state.replayOpen) return;

  const r = state.replayCache[state.activeId];
  const inits = getReplayInitsList(r, state.activeModel);
  syncReplayControls(inits);

  if (!r || !inits.length || state.replayInitMs == null) {
    renderChart("replay-chart", { obs: [], fc: [], minT: null, maxT: null });
    document.getElementById("replay-stats").innerHTML = "";
    return;
  }

  const mObj = r.models[state.activeModel];
  const horizonH = mObj.horizon_hours || (state.activeModel === "gfs" ? 120 : 48);
  const rows = mObj.inits[String(state.replayInitMs)] || [];

  const fc = rows.map(arr => ({
    t: state.replayInitMs + arr[0] * HOUR_MS,
    lead: arr[0],
    mos: arr[1],
    q10: arr[2],
    q90: arr[3],
    raw: arr[4]
  }));

  const winStart = state.replayInitMs - 12 * HOUR_MS;
  const fcEnd = fc.length ? fc[fc.length - 1].t : (state.replayInitMs + horizonH * HOUR_MS);
  const winEnd = Math.max(fcEnd, state.replayInitMs + horizonH * HOUR_MS);

  const obs = (r.obs || [])
    .filter(o => o[0] >= winStart && o[0] <= winEnd)
    .map(o => ({ t: o[0], obs: o[1], spd: null }));

  const utcHr = pad2(new Date(state.replayInitMs).getUTCHours());
  document.getElementById("replay-horizon-label").textContent =
    `${state.activeModel.toUpperCase()} ${utcHr}Z (${fmtMstFull(state.replayInitMs)}) → +${horizonH}h`;

  renderChart("replay-chart", {
    obs,
    fc,
    minT: winStart,
    maxT: winEnd,
    replayInitMs: state.replayInitMs
  });

  const m = computePostInitMetrics(obs, fc, state.replayInitMs);
  const peakFc = fc.length ? Math.max(...fc.map(d => d.mos ?? 0)).toFixed(1) : "—";

  document.getElementById("replay-stats").innerHTML = `
    <div class="stat"><div class="k">Post-Init MOS MAE (+${horizonH}h)</div><div class="v">${m ? m.mosMae + " mph" : "—"}</div></div>
    <div class="stat"><div class="k">Post-Init Raw ${state.activeModel.toUpperCase()} MAE</div><div class="v">${m ? m.rawMae + " mph" : "—"}</div></div>
    <div class="stat"><div class="k">Post-Init PI80 Coverage</div><div class="v">${m ? m.pi80Cov + "%" : "—"}</div></div>
    <div class="stat"><div class="k">Peak Forecast / Peak Obs</div><div class="v" style="font-size:0.95rem;">${peakFc} / ${m ? m.peakObs : "—"} mph</div></div>
  `;
}

async function ensureReplayLoaded(sid) {
  if (!sid) return null;
  if (state.replayCache[sid]) return state.replayCache[sid];
  try {
    const resp = await fetch(`data/${sid}_replay.json?t=${Date.now()}`);
    if (resp.ok) {
      state.replayCache[sid] = await resp.json();
      return state.replayCache[sid];
    }
  } catch (e) {}
  return null;
}

async function toggleReplayPanel() {
  state.replayOpen = !state.replayOpen;
  document.getElementById("replay-body").classList.toggle("open", state.replayOpen);
  document.getElementById("replay-toggle-btn").setAttribute("aria-expanded", String(state.replayOpen));
  document.getElementById("replay-toggle-pill").textContent =
    state.replayOpen ? "▾ Hide Init Replay" : "▸ Show Init Replay";

  if (state.replayOpen) {
    await ensureReplayLoaded(state.activeId);
    drawReplaySection();
  }
}

function onReplayPickerChange() {
  const dateStr = document.getElementById("replay-date-input").value;
  const mstHour = Number(document.getElementById("replay-cycle-select").value);
  if (!dateStr || Number.isNaN(mstHour)) return;
  const [y, m, d] = dateStr.split("-").map(Number);
  const targetMs = Date.UTC(y, m - 1, d, mstHour, 0, 0) - MST_OFFSET_MS;
  const inits = getReplayInitsList(state.replayCache[state.activeId], state.activeModel);
  state.replayInitMs = findNearestInitMs(inits, targetMs);
  drawReplaySection();
}

function stepReplayIndex(delta) {
  const inits = getReplayInitsList(state.replayCache[state.activeId], state.activeModel);
  if (!inits.length || state.replayInitMs == null) return;
  const curIdx = inits.indexOf(state.replayInitMs);
  const nextIdx = Math.min(inits.length - 1, Math.max(0, (curIdx === -1 ? inits.length - 1 : curIdx) + delta));
  state.replayInitMs = inits[nextIdx];
  drawReplaySection();
}

function setModel(modelKey) {
  state.activeModel = modelKey;
  document.getElementById("btn-gfs").classList.toggle("active", modelKey === "gfs");
  document.getElementById("btn-hrrr").classList.toggle("active", modelKey === "hrrr");
  updateLabels();
  drawLiveSection();
  drawReplaySection();
}

async function selectStation(sid) {
  state.activeId = sid;
  renderStationList();
  const meta = state.stations.find(s => s.station_id === sid) || {};
  document.getElementById("station-title").textContent = `${sid} — ${meta.name || sid}`;
  document.getElementById("station-subtitle").textContent =
    `Group: ${meta.network_group || "—"} | Role: ${meta.station_role || "—"} | Elev: ${Math.round(meta.elevation_m || 0)} m`;

  const ts = Date.now();
  const livePromise = fetch(`data/${sid}.json?t=${ts}`).then(r => r.json());
  const replayPromise = state.replayOpen ? ensureReplayLoaded(sid) : Promise.resolve(null);

  const [livePayload] = await Promise.all([livePromise, replayPromise]);
  state.currentLive = livePayload;

  if (livePayload && livePayload.model_updated_utc) {
    document.getElementById("updated-label").textContent = `Updated: ${fmtMstFull(parseIsoMs(livePayload.model_updated_utc))}`;
  }

  updateLabels();
  drawLiveSection();
  drawReplaySection();
}

async function init() {
  const resp = await fetch(`data/stations_index.json?t=${Date.now()}`);
  const data = await resp.json();
  const list = Array.isArray(data) ? data : (data.stations || []);
  state.stations = list;
  if (!Array.isArray(data)) {
    if (data.model_runs) state.globalRunMeta = data.model_runs;
    if (data.model_updated_utc) {
      document.getElementById("updated-label").textContent = `Updated: ${fmtMstFull(parseIsoMs(data.model_updated_utc))}`;
    }
  }
  renderStationList();
  if (state.stations.length) {
    await selectStation(state.stations[0].station_id);
  }
}

document.getElementById("filter-input").addEventListener("input", e => {
  state.filterText = e.target.value;
  renderStationList();
});

init();