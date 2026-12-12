const map = L.map("map").setView([35.25, -111.68], 8);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors"
}).addTo(map);

let gustChartInstance = null;

function renderGustChart(stationName, points) {
  const wrap = document.getElementById("chartWrap");
  const canvas = document.getElementById("gustChart");
  if (!points.length) {
    wrap.style.display = "none";
    return;
  }
  wrap.style.display = "block";

  const labels = points.map(pt => pt.time_utc.slice(5, 16).replace("T", " ") + "Z");
  const mosVals = points.map(pt => pt.mos_gust_mph);
  const rawVals = points.map(pt => pt.raw_gust_mph);
  const q10Vals = points.map(pt => pt.gust_q10_mph ?? null);
  const q90Vals = points.map(pt => pt.gust_q90_mph ?? null);

  if (gustChartInstance) {
    gustChartInstance.destroy();
  }

  gustChartInstance = new Chart(canvas, {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "MOS Gust (mph)",
          data: mosVals,
          borderColor: "#1a73e8",
          backgroundColor: "rgba(26, 115, 232, 0.10)",
          tension: 0.25,
          fill: false
        },
        {
          label: "P90 Gust (mph)",
          data: q90Vals,
          borderColor: "rgba(26, 115, 232, 0.35)",
          backgroundColor: "rgba(26, 115, 232, 0.14)",
          borderWidth: 1,
          pointRadius: 0,
          tension: 0.25,
          fill: "+1"
        },
        {
          label: "P10 Gust (mph)",
          data: q10Vals,
          borderColor: "rgba(26, 115, 232, 0.35)",
          backgroundColor: "rgba(26, 115, 232, 0.14)",
          borderWidth: 1,
          pointRadius: 0,
          tension: 0.25,
          fill: false
        },
        {
          label: "Raw Gust (mph)",
          data: rawVals,
          borderColor: "#6c757d",
          borderDash: [5, 4],
          tension: 0.25,
          fill: false
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        title: { display: true, text: `${stationName} — Hourly Gust Forecast (P10–P90)` }
      },
      scales: {
        y: { beginAtZero: true, title: { display: true, text: "mph" } }
      }
    }
  });
}

async function loadStation(stationId) {
  const res = await fetch(`./data/${stationId}.json`);
  const data = await res.json();
  const m = data.model_metrics || {};
  const sm = data.station_metrics || m;
  const pts = (data.forecast || []).slice(0, 48);

  const cvText = m.cv_mos_mae_mph != null
    ? ` · Pooled CV MAE (${m.cv_folds} folds): <strong>${m.cv_mos_mae_mph} mph</strong>`
    : "";
  const piText = sm.pi80_coverage != null
    ? ` · PI80 Cov: <strong>${Math.round(sm.pi80_coverage * 100)}%</strong> (width ${sm.pi80_avg_width_mph ?? "-"} mph)`
    : "";

  document.getElementById("details").innerHTML = `
    <h3>${data.name} (${data.id})</h3>
    <p><strong>Model:</strong> ${(m.model_key || "hrrr").toUpperCase()} · <strong>Network:</strong> ${data.network} · <strong>Elev:</strong> ${data.elevation_m} m</p>
    <p><strong>Station Holdout MAE:</strong> ${sm.mos_mae_mph ?? "-"} mph (Raw NWP: ${sm.raw_nwp_mae_mph ?? "-"} mph)${cvText}${piText}</p>
  `;

  renderGustChart(data.name, pts);

  const rows = pts.map(pt => {
    const band = (pt.gust_q10_mph != null && pt.gust_q90_mph != null)
      ? `${pt.gust_q10_mph}–${pt.gust_q90_mph}`
      : "-";
    return `
      <tr>
        <td>${pt.time_utc.slice(5, 16).replace("T", " ")}Z</td>
        <td>${pt.raw_gust_mph ?? "-"}</td>
        <td><strong>${pt.mos_gust_mph ?? "-"}</strong></td>
        <td>${band}</td>
      </tr>
    `;
  }).join("");

  document.getElementById("tableWrap").innerHTML = `
    <table>
      <thead><tr><th>Hour (UTC)</th><th>Raw Gust</th><th>MOS Gust</th><th>P10–P90</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>
  `;
}

async function init() {
  const res = await fetch("./data/stations.json");
  const stations = await res.json();
  document.getElementById("status").textContent = `${stations.length} stations loaded. Click a pin.`;

  stations.forEach(st => {
    const marker = L.marker([st.lat, st.lon]).addTo(map);
    marker.bindTooltip(`${st.id}: ${st.name}`);
    marker.on("click", () => loadStation(st.id));
  });
}

init();
