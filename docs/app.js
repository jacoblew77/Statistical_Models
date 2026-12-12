const map = L.map("map").setView([35.25, -111.68], 10);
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
          backgroundColor: "rgba(26, 115, 232, 0.12)",
          tension: 0.25,
          fill: true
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
        title: { display: true, text: `${stationName} — Hourly Gust Forecast` }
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
  const pts = (data.forecast || []).slice(0, 24);

  const cvText = m.cv_mos_mae_mph != null
    ? ` · Pooled CV MAE (${m.cv_folds} folds): <strong>${m.cv_mos_mae_mph} mph</strong>`
    : "";

  document.getElementById("details").innerHTML = `
    <h3>${data.name} (${data.id})</h3>
    <p><strong>Network:</strong> ${data.network} · <strong>Elev:</strong> ${data.elevation_m} m</p>
    <p><strong>Station Holdout MAE:</strong> ${sm.mos_mae_mph ?? "-"} mph (Raw NWP: ${sm.raw_nwp_mae_mph ?? "-"} mph)${cvText}</p>
  `;

  renderGustChart(data.name, pts);

  const rows = pts.map(pt => `
    <tr>
      <td>${pt.time_utc.slice(5, 16).replace("T", " ")}Z</td>
      <td>${pt.raw_gust_mph ?? "-"}</td>
      <td><strong>${pt.mos_gust_mph ?? "-"}</strong></td>
    </tr>
  `).join("");

  document.getElementById("tableWrap").innerHTML = `
    <table>
      <thead><tr><th>Hour (UTC)</th><th>Raw Gust</th><th>MOS Gust</th></tr></thead>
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
