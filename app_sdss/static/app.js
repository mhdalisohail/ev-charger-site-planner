// TwinCities EV SDSS — Interactive Spatial Decision Support Frontend (GIE-419)

const STATE = {
  overview: null,
  activeOpt: null,
  riskMode: "robust_q95",
  lastClickLatLon: null,
  map: null,
  layers: {
    roads: null,
    zones: null,
    flagships: null,
    radius: null,
    optimal: null,
    subs: null,
    pin: null,
  },
  charts: {
    scenarios: null,
    subs: null,
    districts: null,
  },
  mcdaScores: {},
};

// ==================== NAVIGATION ====================
function goToPage(pageId) {
  document.querySelectorAll(".page-view").forEach(el => el.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach(el => el.classList.remove("active"));
  const target = document.getElementById(pageId);
  if (target) target.classList.add("active");
  const btn = document.querySelector(`.nav-btn[data-page="${pageId}"]`);
  if (btn) btn.classList.add("active");

  if (pageId === "page-map" && STATE.map) {
    setTimeout(() => STATE.map.invalidateSize(), 120);
  }
  if (pageId === "page-grid" && STATE.activeOpt) {
    renderGridAndEquityAudit(STATE.activeOpt);
  }
  if (pageId === "page-scenarios" && STATE.overview) {
    renderScenarioComparison();
  }
}

document.addEventListener("DOMContentLoaded", () => {
  document.querySelectorAll(".nav-btn").forEach(btn => {
    btn.addEventListener("click", () => goToPage(btn.dataset.page));
  });

  // Optimizer sliders
  const bindSlider = (id, labelId, fmt) => {
    const el = document.getElementById(id);
    const lbl = document.getElementById(labelId);
    if (el && lbl) {
      el.addEventListener("input", () => { lbl.textContent = fmt(el.value); });
    }
  };
  bindSlider("opt-bud", "opt-bud-val", v => `${v}M`);
  bindSlider("opt-det", "opt-det-val", v => `${Number(v).toFixed(1)} km`);
  bindSlider("opt-mult", "opt-mult-val", v => `${Number(v).toFixed(1)}×`);
  bindSlider("insp-chg-slider", "insp-chg-val", v => `${v} plugs`);

  bindSlider("mcda-d", "mcda-d-val", v => `${v}%`);
  bindSlider("mcda-g", "mcda-g-val", v => `${v}%`);
  bindSlider("mcda-a", "mcda-a-val", v => `${v}%`);
  bindSlider("mcda-c", "mcda-c-val", v => `${v}%`);
  bindSlider("mcda-e", "mcda-e-val", v => `${v}%`);

  document.getElementById("insp-chg-slider").addEventListener("change", () => {
    if (STATE.lastClickLatLon) {
      assessPoint(STATE.lastClickLatLon.lat, STATE.lastClickLatLon.lon);
    }
  });

  // Map controls
  document.getElementById("map-color-mode").addEventListener("change", renderMapLayers);
  ["chk-zones", "chk-flagships", "chk-optimal", "chk-radius", "chk-subs", "chk-roads"].forEach(id => {
    document.getElementById(id).addEventListener("change", syncLayerVisibility);
  });

  initMap();
  initDashboard();
});

// ==================== INITIALIZATION ====================
async function initDashboard() {
  const pill = document.querySelector(".status-pill");
  if (pill) pill.innerHTML = `<span class="dot-live"></span> Loading SDSS Layers...`;
  try {
    const res = await fetch("/api/sdss/overview");
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const data = await res.json();
    STATE.overview = data;
    data.zones.forEach(z => { STATE.mcdaScores[z.site_id] = z.mcda_score; });

    document.getElementById("kpi-zones").textContent = data.summary.total_zones.toLocaleString();
    document.getElementById("kpi-subs").textContent = data.summary.substations_count;
    document.getElementById("kpi-headroom").textContent = `${data.summary.total_headroom_mw} MW total headroom`;
    document.getElementById("kpi-bottlenecks").textContent = data.summary.bottleneck_zones;

    // Default active optimization = Baseline 2026
    STATE.activeOpt = data.presets.baseline_2026;
    renderMapLayers();
    setTimeout(() => STATE.map && STATE.map.invalidateSize(), 150);
    renderOptimizationResults(STATE.activeOpt);
    renderScenarioComparison();
    renderGridAndEquityAudit(STATE.activeOpt);
    runMcda(true);
    if (pill) pill.innerHTML = `<span class="dot-live"></span> Gurobi MILP Ready`;
  } catch (err) {
    console.error("Failed to initialize SDSS dashboard:", err);
    if (pill) pill.innerHTML = `Error loading data`;
    const box = document.getElementById("inspector-body");
    if (box) {
      box.innerHTML = `<div class="callout callout-warn" style="margin:0;"><strong>Data load issue:</strong> ${err.message}. Try refreshing in a few seconds.</div>`;
    }
  }
}

// ==================== MAP LOGIC ====================
function initMap() {
  if (STATE.map) return;
  const mapEl = document.getElementById("sdss-map");
  if (!mapEl) return;
  STATE.map = L.map("sdss-map", { preferCanvas: true }).setView([33.665, 73.065], 11);
  L.tileLayer("https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png", {
    attribution: "&copy; OpenStreetMap &copy; CARTO",
    maxZoom: 18,
  }).addTo(STATE.map);

  STATE.layers.roads = L.layerGroup().addTo(STATE.map);
  STATE.layers.radius = L.layerGroup().addTo(STATE.map);
  STATE.layers.zones = L.layerGroup().addTo(STATE.map);
  STATE.layers.flagships = L.layerGroup().addTo(STATE.map);
  STATE.layers.optimal = L.layerGroup().addTo(STATE.map);
  STATE.layers.subs = L.layerGroup().addTo(STATE.map);
  STATE.layers.pin = L.layerGroup().addTo(STATE.map);

  STATE.map.on("click", e => {
    STATE.lastClickLatLon = e.latlng;
    assessPoint(e.latlng.lat, e.latlng.lng);
  });
  setTimeout(() => STATE.map && STATE.map.invalidateSize(), 120);
}

function getZoneColor(z, mode) {
  if (mode === "demand") {
    const v = z.pred_sessions_mean;
    return v >= 135 ? "#dc2626" : v >= 100 ? "#f59e0b" : v >= 70 ? "#0ea5e9" : "#64748b";
  }
  if (mode === "mcda") {
    const s = STATE.mcdaScores[z.site_id] ?? z.mcda_score ?? 50;
    return s >= 70 ? "#059669" : s >= 55 ? "#10b981" : s >= 42 ? "#f59e0b" : "#94a3b8";
  }
  if (mode === "headroom") {
    const h = z.transformer_headroom_kw;
    return h >= 2000 ? "#059669" : h >= 1000 ? "#0ea5e9" : h >= 650 ? "#f59e0b" : "#dc2626";
  }
  // bottleneck
  return z.grid_bottleneck_flag === 1 ? "#dc2626" : "#0ea5e9";
}

function renderMapLayers() {
  if (!STATE.overview || !STATE.map) return;
  const mode = document.getElementById("map-color-mode").value;
  const { zones, substations_geojson, roads_geojson } = STATE.overview;

  Object.keys(STATE.layers).forEach(k => {
    if (k !== "pin" && STATE.layers[k]) STATE.layers[k].clearLayers();
  });

  // Roads
  if (roads_geojson) {
    L.geoJSON(roads_geojson, {
      style: { color: "#475569", weight: 2.5, opacity: 0.55, dashArray: "4 4" }
    }).addTo(STATE.layers.roads);
  }

  // Zones & Flagships
  zones.forEach(z => {
    const col = getZoneColor(z, mode);
    if (z.is_flagship === 1) {
      const m = L.circleMarker([z.lat, z.lon], {
        radius: 6,
        color: "#0f172a",
        weight: 1.4,
        fillColor: col,
        fillOpacity: 0.9,
      });
      m.bindTooltip(`<strong>${z.name}</strong><br>Demand: ${z.pred_sessions_mean} / day<br>MCDA: ${(STATE.mcdaScores[z.site_id] ?? z.mcda_score).toFixed(1)}<br>Headroom: ${z.transformer_headroom_kw} kW`);
      m.on("click", ev => {
        L.DomEvent.stopPropagation(ev);
        STATE.lastClickLatLon = { lat: z.lat, lon: z.lon };
        assessPoint(z.lat, z.lon);
      });
      m.addTo(STATE.layers.flagships);
    } else {
      const m = L.circleMarker([z.lat, z.lon], {
        radius: 2.8,
        stroke: false,
        fillColor: col,
        fillOpacity: 0.45,
      });
      m.on("click", ev => {
        L.DomEvent.stopPropagation(ev);
        STATE.lastClickLatLon = { lat: z.lat, lon: z.lon };
        assessPoint(z.lat, z.lon);
      });
      m.addTo(STATE.layers.zones);
    }
  });

  // Optimal Gurobi Hubs + service radii
  if (STATE.activeOpt && STATE.activeOpt.selected_hubs) {
    const detourMeters = (STATE.activeOpt.max_detour_km || 5.0) * 1000.0;
    STATE.activeOpt.selected_hubs.forEach(h => {
      L.circle([h.lat, h.lon], {
        radius: detourMeters * 0.45, // visual non-cluttered core catchment ring
        color: "#10b981",
        weight: 1,
        opacity: 0.4,
        fillColor: "#10b981",
        fillOpacity: 0.06,
        interactive: false,
      }).addTo(STATE.layers.radius);

      const mk = L.circleMarker([h.lat, h.lon], {
        radius: 9,
        color: "#064e3b",
        weight: 2.5,
        fillColor: "#10b981",
        fillOpacity: 0.95,
      });
      mk.bindPopup(
        `<div style="font-family:inherit;font-size:12px;">
          <strong style="color:#065f46;">OPTIMAL HUB: ${h.name}</strong><br>
          Chargers: <b>${h.installed_chargers} × 120 kW</b> (${h.rated_power_kw} kW)<br>
          Reserved Load: <b>${h.reserved_grid_kw} kW</b><br>
          Allocated Demand: <b>${h.sessions_allocated}</b>/day (${h.utilization_pct}%)<br>
          CAPEX: <b>PKR ${(h.capex_pkr / 1e6).toFixed(2)}M</b><br>
          Substation: ${h.nearest_substation}
        </div>`
      );
      mk.addTo(STATE.layers.optimal);
    });
  }

  // Substations
  if (substations_geojson && substations_geojson.features) {
    substations_geojson.features.forEach(f => {
      const p = f.properties;
      const icon = L.divIcon({
        className: "sub-icon",
        html: `<div style="width:14px;height:14px;background:#1e3a5f;border:2px solid #ffffff;border-radius:3px;box-shadow:0 1px 4px rgba(0,0,0,0.35);"></div>`,
        iconSize: [14, 14],
        iconAnchor: [7, 7],
      });
      L.marker([p.lat, p.lon], { icon })
        .bindTooltip(`<strong>${p.name}</strong><br>${p.voltage_kv} kV · ${p.rated_mva} MVA<br>Headroom: ${p.headroom_kw} kW`)
        .addTo(STATE.layers.subs);
    });
  }

  syncLayerVisibility();
}

function syncLayerVisibility() {
  const map = STATE.map;
  if (!map) return;
  const pairs = [
    ["chk-zones", "zones"],
    ["chk-flagships", "flagships"],
    ["chk-optimal", "optimal"],
    ["chk-radius", "radius"],
    ["chk-subs", "subs"],
    ["chk-roads", "roads"],
  ];
  pairs.forEach(([chkId, layerKey]) => {
    const on = document.getElementById(chkId).checked;
    const lyr = STATE.layers[layerKey];
    if (!lyr) return;
    if (on && !map.hasLayer(lyr)) map.addLayer(lyr);
    if (!on && map.hasLayer(lyr)) map.removeLayer(lyr);
  });
}

// ==================== CLICK-ANYWHERE RULE ENGINE ====================
async function assessPoint(lat, lon) {
  const plugs = Number(document.getElementById("insp-chg-slider").value);
  const detour = Number(document.getElementById("opt-det").value) || 5.0;

  STATE.layers.pin.clearLayers();
  L.circleMarker([lat, lon], {
    radius: 7, color: "#be123c", weight: 2.5, fillColor: "#fb7185", fillOpacity: 0.7
  }).addTo(STATE.layers.pin);

  const box = document.getElementById("inspector-body");
  box.innerHTML = `<p style="font-size:12px;color:var(--ink-muted);">Evaluating spatial rules...</p>`;

  const res = await fetch("/api/sdss/site-assess", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lat, lon, max_detour_km: detour, requested_chargers: plugs }),
  });
  const d = await res.json();

  const vClass = d.rules_passed === 4 ? "verdict-pass" : (d.rules_passed >= 2 ? "verdict-warn" : "verdict-fail");
  const rulesHtml = d.rules.map(r => `
    <div class="rule-item">
      <div>
        <div style="font-weight:600;">${r.rule}</div>
        <div class="rule-meta">${r.observed} (limit: ${r.threshold})</div>
      </div>
      <span class="badge ${r.passed ? "badge-pass" : "badge-fail"}">${r.passed ? "PASS" : "FAIL"}</span>
    </div>
  `).join("");

  box.innerHTML = `
    <div class="verdict-box ${vClass}">${d.verdict} (${d.rules_passed}/${d.rules_total} rules)</div>
    <div style="margin-bottom:10px;">
      <div class="kv-row"><span class="kv-k">District</span><span class="kv-v" style="font-family:inherit;">${d.district}</span></div>
      <div class="kv-row"><span class="kv-k">Nearest Zone</span><span class="kv-v" style="font-family:inherit;">${d.nearest_zone}</span></div>
      <div class="kv-row"><span class="kv-k">Nearest Grid</span><span class="kv-v" style="font-family:inherit;">${d.nearest_substation} (${d.substation_dist_km} km)</span></div>
      <div class="kv-row"><span class="kv-k">Predicted Demand</span><span class="kv-v">${d.pred_demand_day} / day</span></div>
      <div class="kv-row"><span class="kv-k">MCDA Suitability</span><span class="kv-v">${d.mcda_score} / 100</span></div>
      <div class="kv-row"><span class="kv-k">Est. CAPEX (${plugs} plugs)</span><span class="kv-v">PKR ${d.est_capex_m_pkr}M</span></div>
    </div>
    <div style="font-size:11.5px;font-weight:700;text-transform:uppercase;color:var(--ink-muted);margin-bottom:6px;">Knowledge-Base Rules</div>
    ${rulesHtml}
  `;
}

// ==================== OPTIMIZATION (GUROBI MILP) ====================
function selectRiskMode(mode) {
  STATE.riskMode = mode;
  document.querySelectorAll(".radio-card").forEach(el => {
    el.classList.toggle("active", el.dataset.risk === mode);
  });
}

function applyPreset(key, btnEl) {
  document.querySelectorAll(".btn-preset").forEach(b => b.classList.remove("active"));
  if (btnEl) btnEl.classList.add("active");
  const p = STATE.overview?.presets?.[key];
  if (!p) return;

  const budM = Math.round(p.budget_pkr / 1e6);
  document.getElementById("opt-bud").value = budM;
  document.getElementById("opt-bud-val").textContent = `${budM}M`;
  document.getElementById("opt-det").value = p.max_detour_km;
  document.getElementById("opt-det-val").textContent = `${Number(p.max_detour_km).toFixed(1)} km`;
  document.getElementById("opt-mult").value = p.ev_multiplier;
  document.getElementById("opt-mult-val").textContent = `${Number(p.ev_multiplier).toFixed(1)}×`;
  selectRiskMode(p.risk_mode || "robust_q95");

  STATE.activeOpt = p;
  renderOptimizationResults(p);
  renderMapLayers();
  renderScenarioComparison();
  renderGridAndEquityAudit(p);
}

async function runLiveOptimization() {
  const btn = document.getElementById("btn-run-opt");
  btn.disabled = true;
  btn.textContent = "Solving Gurobi MILP...";
  document.querySelectorAll(".btn-preset").forEach(b => b.classList.remove("active"));

  try {
    const payload = {
      budget_m_pkr: Number(document.getElementById("opt-bud").value),
      max_detour_km: Number(document.getElementById("opt-det").value),
      ev_multiplier: Number(document.getElementById("opt-mult").value),
      risk_mode: STATE.riskMode,
    };
    const res = await fetch("/api/sdss/optimize", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    STATE.activeOpt = data;
    renderOptimizationResults(data);
    renderMapLayers();
    renderScenarioComparison();
    renderGridAndEquityAudit(data);
  } finally {
    btn.disabled = false;
    btn.textContent = "Solve Optimal Siting Plan (Gurobi)";
  }
}

function renderOptimizationResults(d) {
  if (!d || d.status !== "optimal") return;

  // Map page KPIs synced with active optimization
  document.getElementById("kpi-hubs").textContent = d.hubs_selected;
  document.getElementById("kpi-chargers").textContent = `${d.total_chargers} DC fast plugs`;
  document.getElementById("kpi-coverage").textContent = `${d.coverage_pct}%`;
  document.getElementById("kpi-districts").textContent = `${d.districts_served} / ${d.districts_total} districts served`;

  // Optimizer KPIs
  document.getElementById("opt-kpi-hubs").textContent = d.hubs_selected;
  document.getElementById("opt-kpi-chg").textContent = `${d.total_chargers} DC fast plugs (120 kW)`;
  document.getElementById("opt-kpi-cov").textContent = `${d.coverage_pct}%`;
  document.getElementById("opt-kpi-served").textContent = `${d.daily_demand_served} / ${d.total_metro_demand} sessions`;
  document.getElementById("opt-kpi-inv").textContent = `PKR ${(d.invested_pkr / 1e6).toFixed(1)}M`;
  document.getElementById("opt-kpi-butil").textContent = `${d.budget_utilization_pct}% of ${(d.budget_pkr / 1e6).toFixed(0)}M cap`;
  document.getElementById("opt-kpi-kw").textContent = `${(d.total_reserved_grid_kw / 1000).toFixed(2)} MW`;
  document.getElementById("opt-kpi-dist").textContent = `${d.districts_served} / ${d.districts_total} districts served`;

  // Financials
  const f = d.financials;
  document.getElementById("opt-financials").innerHTML = `
    <div class="kv-row"><span class="kv-k">Annual Energy</span><span class="kv-v">${f.annual_kwh_mwh.toLocaleString()} MWh</span></div>
    <div class="kv-row"><span class="kv-k">Gross Revenue</span><span class="kv-v">PKR ${f.annual_revenue_m_pkr}M/yr</span></div>
    <div class="kv-row"><span class="kv-k">Net Operating Profit</span><span class="kv-v">PKR ${f.annual_net_profit_m_pkr}M/yr</span></div>
    <div class="kv-row"><span class="kv-k">Simple Payback</span><span class="kv-v">${f.payback_years} yrs</span></div>
    <div class="kv-row"><span class="kv-k">5-Year ROI</span><span class="kv-v">${f.roi_5yr_pct}%</span></div>
    <div class="kv-row"><span class="kv-k">CO₂ Avoided</span><span class="kv-v">${f.co2_avoided_tons_yr.toLocaleString()} t/yr</span></div>
  `;

  // Selected Hubs table
  const tbody = document.querySelector("#opt-hubs-table tbody");
  tbody.innerHTML = d.selected_hubs.map(h => `
    <tr>
      <td class="mono">${h.site_id}</td>
      <td><strong>${h.name}</strong></td>
      <td>${h.land_use_type.replace(/_/g, " ")}</td>
      <td>${h.nearest_substation}</td>
      <td class="num">${h.installed_chargers}</td>
      <td class="num">${h.reserved_grid_kw}</td>
      <td class="num">${h.utilization_pct}%</td>
      <td class="num">${(h.capex_pkr / 1e6).toFixed(2)}</td>
    </tr>
  `).join("");
}

// ==================== SCENARIO COMPARISON ====================
function renderScenarioComparison() {
  if (!STATE.overview || !STATE.overview.presets) return;
  const presets = [
    STATE.overview.presets.baseline_2026,
    STATE.overview.presets.midterm_2028,
    STATE.overview.presets.nevp_2030,
  ];

  const cardsEl = document.getElementById("scenario-cards");
  cardsEl.innerHTML = presets.map((p, i) => `
    <div class="card" style="border-top:3px solid ${["#0284c7", "#059669", "#1e3a5f"][i]};">
      <div class="eyebrow">${p.label}</div>
      <div class="kpi-value" style="margin:2px 0 8px;">${p.hubs_selected} Hubs &middot; ${p.total_chargers} Plugs</div>
      <div class="kv-row"><span class="kv-k">Demand Coverage</span><span class="kv-v">${p.coverage_pct}%</span></div>
      <div class="kv-row"><span class="kv-k">Invested CAPEX</span><span class="kv-v">PKR ${(p.invested_pkr / 1e6).toFixed(1)}M</span></div>
      <div class="kv-row"><span class="kv-k">Districts Served</span><span class="kv-v">${p.districts_served} / ${p.districts_total}</span></div>
      <div class="kv-row"><span class="kv-k">Payback / 5-Yr ROI</span><span class="kv-v">${p.financials.payback_years}y / ${p.financials.roi_5yr_pct}%</span></div>
    </div>
  `).join("");

  // Grouped chart
  const ctx = document.getElementById("chart-scenarios");
  if (STATE.charts.scenarios) STATE.charts.scenarios.destroy();
  STATE.charts.scenarios = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["Baseline 2026", "Mid-Term 2028", "NEVP 2030"],
      datasets: [
        { label: "Selected Hubs", data: presets.map(p => p.hubs_selected), backgroundColor: "#1e3a5f", borderRadius: 5 },
        { label: "DC Fast Plugs", data: presets.map(p => p.total_chargers), backgroundColor: "#10b981", borderRadius: 5 },
        { label: "Coverage (%)", data: presets.map(p => p.coverage_pct), backgroundColor: "#0284c7", borderRadius: 5 },
      ]
    },
    options: {
      responsive: true,
      plugins: { legend: { position: "bottom" } },
      scales: { y: { beginAtZero: true } }
    }
  });

  // ML-Only vs SDSS comparison box
  const cmp = STATE.activeOpt?.ml_vs_sdss;
  if (cmp) {
    document.getElementById("ml-vs-sdss-box").innerHTML = `
      <div class="table-wrap">
        <table class="sdss-table">
          <thead>
            <tr><th>Metric (Active Budget)</th><th class="num">ML-Only Greedy</th><th class="num">SDSS Gurobi MILP</th></tr>
          </thead>
          <tbody>
            <tr><td>Selected Hubs</td><td class="num">${cmp.naive_hubs}</td><td class="num"><strong>${cmp.sdss_hubs}</strong></td></tr>
            <tr><td>Total Chargers</td><td class="num">${cmp.naive_chargers}</td><td class="num"><strong>${cmp.sdss_chargers}</strong></td></tr>
            <tr><td>Districts Served</td><td class="num">${cmp.naive_districts_served}</td><td class="num"><strong>${cmp.sdss_districts_served}</strong></td></tr>
            <tr><td>Charging Deserts (0 Hubs)</td><td class="num"><span class="badge badge-fail">${cmp.naive_charging_deserts}</span></td><td class="num"><span class="badge badge-pass">${cmp.sdss_charging_deserts}</span></td></tr>
            <tr><td>High-Stress / Overloaded Grids</td><td class="num"><span class="badge badge-fail">${cmp.naive_overloaded_subs}</span></td><td class="num"><span class="badge badge-pass">${cmp.sdss_overloaded_subs}</span></td></tr>
            <tr><td>Peak Substation Utilization</td><td class="num">${cmp.naive_max_sub_util_pct}%</td><td class="num"><strong>${cmp.sdss_max_sub_util_pct}%</strong></td></tr>
          </tbody>
        </table>
      </div>
      <div class="callout callout-warn mt-12" style="margin-bottom:0;font-size:12px;">
        <strong>Key Comparison:</strong> Unconstrained ML-only placement chases raw demand hotspots without enforcing substation headroom bounds, driving peak substation load to <b>${cmp.naive_max_sub_util_pct}%</b> (${cmp.naive_overloaded_subs} high-stress/overloaded grids). SDSS Gurobi MILP caps peak utilization at <b>${cmp.sdss_max_sub_util_pct}%</b> with <b>${cmp.sdss_overloaded_subs}</b> overloaded substations while serving <b>${cmp.sdss_districts_served}</b> districts.
      </div>
    `;
  }
}

// ==================== MCDA WEIGHTED OVERLAY ====================
function setMcdaPreset(d, g, a, c, e) {
  const vals = [["mcda-d", d], ["mcda-g", g], ["mcda-a", a], ["mcda-c", c], ["mcda-e", e]];
  vals.forEach(([id, v]) => {
    document.getElementById(id).value = v;
    document.getElementById(`${id}-val`).textContent = `${v}%`;
  });
  runMcda(false);
}

async function runMcda(silent = false) {
  const payload = {
    demand: Number(document.getElementById("mcda-d").value),
    grid: Number(document.getElementById("mcda-g").value),
    access: Number(document.getElementById("mcda-a").value),
    cost: Number(document.getElementById("mcda-c").value),
    equity: Number(document.getElementById("mcda-e").value),
  };
  const res = await fetch("/api/sdss/mcda", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  STATE.mcdaScores = data.zone_scores;

  const tbody = document.querySelector("#mcda-table tbody");
  tbody.innerHTML = data.top_sites.map((s, i) => `
    <tr>
      <td class="mono"><strong>#${i + 1}</strong></td>
      <td><strong>${s.name}</strong></td>
      <td>${s.district_zone}</td>
      <td class="num"><span class="badge ${s.mcda_score >= 68 ? "badge-pass" : "badge-info"}">${s.mcda_score.toFixed(1)}</span></td>
      <td class="num">${s.c_demand.toFixed(0)}</td>
      <td class="num">${s.c_grid.toFixed(0)}</td>
      <td class="num">${s.c_access.toFixed(0)}</td>
      <td class="num">${s.c_cost.toFixed(0)}</td>
      <td class="num">${s.c_equity.toFixed(0)}</td>
    </tr>
  `).join("");

  if (!silent && document.getElementById("map-color-mode").value === "mcda") {
    renderMapLayers();
  }
}

// ==================== GRID & EQUITY AUDIT ====================
function renderGridAndEquityAudit(d) {
  if (!d || !d.substation_audit) return;

  // Substation load chart
  const subCtx = document.getElementById("chart-subs");
  if (STATE.charts.subs) STATE.charts.subs.destroy();
  const topSubs = d.substation_audit.slice(0, 12);
  STATE.charts.subs = new Chart(subCtx, {
    type: "bar",
    data: {
      labels: topSubs.map(s => s.name.replace("IESCO ", "").replace(" Grid", "")),
      datasets: [
        { label: "Reserved EV Load (kW)", data: topSubs.map(s => s.reserved_kw), backgroundColor: "#10b981", borderRadius: 4 },
        { label: "Remaining Headroom (kW)", data: topSubs.map(s => s.remaining_kw), backgroundColor: "#cbd5e1", borderRadius: 4 },
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { position: "bottom" } },
      scales: { x: { stacked: true, beginAtZero: true }, y: { stacked: true } }
    }
  });

  // District equity chart
  const dCtx = document.getElementById("chart-districts");
  if (STATE.charts.districts) STATE.charts.districts.destroy();
  STATE.charts.districts = new Chart(dCtx, {
    type: "bar",
    data: {
      labels: d.district_coverage.map(r => r.district.split("/")[0].trim()),
      datasets: [{
        label: "Chargers Placed",
        data: d.district_coverage.map(r => r.chargers_placed),
        backgroundColor: d.district_coverage.map(r => r.chargers_placed > 0 ? "#0284c7" : "#ef4444"),
        borderRadius: 4,
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true } }
    }
  });

  // Safety ledger table
  const tbody = document.querySelector("#subs-audit-table tbody");
  tbody.innerHTML = d.substation_audit.map(s => {
    const cls = s.status === "CRITICAL" ? "badge-fail" : (s.status === "WATCH" ? "badge-warn" : "badge-pass");
    return `
      <tr>
        <td class="mono">${s.sub_id}</td>
        <td><strong>${s.name}</strong></td>
        <td class="num">${s.rated_mva}</td>
        <td class="num">${s.headroom_kw.toLocaleString()}</td>
        <td class="num">${s.reserved_kw.toLocaleString()}</td>
        <td class="num">${s.remaining_kw.toLocaleString()}</td>
        <td class="num">${s.utilization_pct}%</td>
        <td class="num">${s.hubs_assigned}</td>
        <td><span class="badge ${cls}">${s.status}</span></td>
      </tr>
    `;
  }).join("");
}
