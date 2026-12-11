const map = L.map("map").setView([35.25, -111.68], 10);
L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  attribution: "&copy; OpenStreetMap contributors"
}).addTo(map);

async function loadStation(stationId) {
  const res = await fetch(`./data/${stationId}.json`);
  const data = await res.json();
  const m = data.model_metrics || {};
  const rows = (data.forecast || []).slice(0, 24).map(pt => `
    <tr>
      <td>${pt.time_utc.slice(5, 16).replace("T", " ")}Z</td>
      <td>${pt.raw_gust_mph ?? "-"}</td>
      <td><strong>${pt.mos_gust_mph ?? "-"}</strong></td>
    </tr>
  `).join("");

  document.getElementById("details").innerHTML = `
    <h3>${data.name} (${data.id})</h3>
    <p><strong>Network:</strong> ${data.network} · <strong>Elev:</strong> ${data.elevation_m} m</p>
    <p><strong>Test MAE:</strong> ${m.mos_mae_mph ?? "-"} mph (Raw NWP: ${m.raw_nwp_mae_mph ?? "-"} mph)</p>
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
