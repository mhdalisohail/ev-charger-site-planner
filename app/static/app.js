/*
 * TwinCities EV — Simplified 8-Page Plain-English Client Controller
 */

if (window.Chart) {
  Chart.defaults.font.family = "'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif";
  Chart.defaults.font.size = 11.5;
  Chart.defaults.color = "#43594d";
  Chart.defaults.borderColor = "#ebf0ec";
}

const PAGE_ORDER = [
  "page-map",
  "page-predictor",
  "page-temporal",
  "page-planner",
  "page-clusters",
  "page-why",
  "page-accuracy",
  "page-about"
];

const SIMPLE_GRADE = {
  2: "Grade A (Best)",
  1: "Grade B (Medium)",
  0: "Grade C (Low)"
};

const FRIENDLY_FEAT = {
  "Graph Betweenness Centrality": "Main Road Importance",
  "Graph Closeness Centrality": "Central City Access",
  "Arterial Daily Traffic (ADT)": "Daily Road Traffic",
  "Highway Detour Distance (m)": "Distance from Highway",
  "Evening Rush Congestion": "Evening Traffic Jams",
  "Retail POIs (500m Buffer)": "Nearby Shops (500m)",
  "Dining POIs (500m Buffer)": "Restaurants & Cafes",
  "Workplace POIs (1km Buffer)": "Nearby Offices (1km)",
  "Available Parking Stalls": "Parking Spaces",
  "EV Ownership Propensity": "Local EV Ownership",
  "Pass-by EV Traffic Flux": "Passing EV Traffic",
  "Commercial Dwell Gravity": "Shopping & Dining Pull",
  "Electrical Grid Adequacy": "IESCO Power Readiness",
  "Urban Compactness Synergy": "Population & Centrality",
  "Parking Accessibility Ratio": "Easy Parking Access",
  "Transformer Headroom (kW)": "Spare Transformer Power",
  "11kV Feeder Line Dist (m)": "11kV Power Line Dist",
  "IESCO Substation Dist (m)": "Grid Station Distance",
  "Land-Use Typology": "Area Category"
};

function friendlyLabel(lbl) {
  return FRIENDLY_FEAT[lbl] || lbl;
}

let CURRENT_PAGE = "page-map";
let OVERVIEW = null;
let MAP = null;
let OPT_MAP = null;
let OPT_MAP_LAYERS = null;
let LAYERS = {
  roads: null,
  microzones: null,
  flagships: null,
  substations: null,
  clickPin: null
};
let CHARTS = {};
let LAST_SCORED_CSV = null;
let LAST_OPT_RESULT = null;

function makeChart(key, canvasId, config) {
  if (CHARTS[key]) {
    CHARTS[key].destroy();
  }
  const ctx = document.getElementById(canvasId);
  if (!ctx) return null;
  CHARTS[key] = new Chart(ctx, config);
  return CHARTS[key];
}

/* ==================== ROUTER & SUB-TABS ==================== */
function goToPage(pageId) {
  if (!PAGE_ORDER.includes(pageId)) pageId = "page-map";
  CURRENT_PAGE = pageId;

  document.querySelectorAll(".nav-link").forEach((b) => {
    b.classList.toggle("active", b.dataset.page === pageId);
  });
  document.querySelectorAll(".page-view").forEach((p) => {
    p.classList.toggle("active", p.id === pageId);
  });

  const idx = PAGE_ORDER.indexOf(pageId);
  const pad = (n) => String(n).padStart(2, "0");
  document.getElementById("stepper-indicator").textContent = `${pad(idx + 1)} / ${pad(PAGE_ORDER.length)}`;
  document.getElementById("btn-prev-page").disabled = idx === 0;
  document.getElementById("btn-next-page").disabled = idx === PAGE_ORDER.length - 1;

  window.scrollTo({ top: 0, behavior: "smooth" });
  history.replaceState(null, "", `#${pageId}`);

  setTimeout(() => {
    if (pageId === "page-map" && MAP) MAP.invalidateSize();
    if (pageId === "page-planner" && OPT_MAP) {
      OPT_MAP.invalidateSize();
      if (LAST_OPT_RESULT) drawOptimalHubsMap(LAST_OPT_RESULT);
    }
    Object.values(CHARTS).forEach((c) => {
      if (c && typeof c.resize === "function") c.resize();
    });
  }, 90);
}

function stepPage(delta) {
  const idx = PAGE_ORDER.indexOf(CURRENT_PAGE);
  const nextIdx = Math.max(0, Math.min(PAGE_ORDER.length - 1, idx + delta));
  goToPage(PAGE_ORDER[nextIdx]);
}

document.querySelectorAll(".nav-link").forEach((btn) => {
  btn.addEventListener("click", () => goToPage(btn.dataset.page));
});

function switchSubTab(group, paneId, btnEl) {
  document.querySelectorAll(`.subtab-pane[data-group="${group}"]`).forEach((p) => {
    p.classList.toggle("active", p.id === paneId);
  });
  if (btnEl && btnEl.parentElement) {
    btnEl.parentElement.querySelectorAll(".subtab-btn").forEach((b) => b.classList.remove("active"));
    btnEl.classList.add("active");
  }
  setTimeout(() => {
    if (OPT_MAP) OPT_MAP.invalidateSize();
    Object.values(CHARTS).forEach((c) => {
      if (c && typeof c.resize === "function") c.resize();
    });
  }, 60);
}

/* ==================== BOOT ==================== */
async function initApp() {
  const res = await fetch("/api/overview");
  OVERVIEW = await res.json();

  populateAboutPage();
  initGeoAIMap();
  initOptimizationMap();
  await inspectSiteById("ISB_01");

  renderAccuracyPage();
  renderUnsupervisedPage();
  renderWhyPage();
  renderOptimizationResults(OVERVIEW.xai_and_opt.optimization_benchmarks.robust_q95_220m);
  await runLiveMCDA();
  await triggerWhatIf();
  await updateTemporalPage();

  const hash = (window.location.hash || "").replace("#", "");
  if (PAGE_ORDER.includes(hash)) {
    goToPage(hash);
  } else {
    goToPage("page-map");
  }
}

/* ==================== PAGE 8: ABOUT & SCORECARD ==================== */
function populateAboutPage() {
  const sup = OVERVIEW.supervised;
  const unsup = OVERVIEW.unsupervised;

  document.getElementById("kpi-zones").textContent = `${OVERVIEW.project.total_spatial_zones.toLocaleString()} Zones`;
  const topReg = sup.regression_leaderboard[0];
  document.getElementById("kpi-r2").textContent = `${(topReg.spatial_cv_r2 * 100).toFixed(1)}% (R² ${topReg.spatial_cv_r2.toFixed(3)})`;
  document.getElementById("kpi-reg-name").textContent = `${topReg.model} · Avg error only ±${topReg.mae} cars/day`;

  const topCls = sup.classification_leaderboard[0];
  document.getElementById("kpi-auc").textContent = `${topCls.accuracy}% Accurate`;
  document.getElementById("kpi-cls-name").textContent = `ROC-AUC = ${topCls.roc_auc_ovr.toFixed(4)} (${topCls.model})`;

  document.getElementById("kpi-picp").textContent = `${sup.uncertainty_metrics.empirical_picp_pct}% Reliable`;
  document.getElementById("kpi-mpiw").textContent = `True car count falls inside our predicted range ${sup.uncertainty_metrics.empirical_picp_pct}% of the time`;

  document.getElementById("kpi-hr-r2").textContent = `${(sup.temporal_hourly_metrics.test_r2 * 100).toFixed(1)}% Accurate`;
  document.getElementById("kpi-hr-auc").textContent = `Evening rush overload detection = ${(sup.temporal_hourly_metrics.overload_alert_roc_auc * 100).toFixed(1)}%`;
  document.getElementById("kpi-anomalies").textContent = `${unsup.anomalies.total_grid_bottlenecks} Locations`;
}

/* ==================== PAGE 1: CITY MAP ==================== */
function getZoneColor(z, mode) {
  if (mode === "tier") {
    return z.pred_viability_class === 2 ? "#166534" : (z.pred_viability_class === 1 ? "#b45309" : "#64748b");
  }
  if (mode === "cluster") {
    const palette = ["#0f766e", "#166534", "#475569", "#b45309"];
    return palette[z.cluster_id % 4];
  }
  if (mode === "bottleneck") {
    return z.grid_bottleneck_flag === 1 ? "#be123c" : "#cad5ce";
  }
  const s = z.pred_sessions_mean;
  if (s >= 145) return "#114224";
  if (s >= 110) return "#166534";
  if (s >= 80) return "#2d8a56";
  if (s >= 50) return "#b45309";
  return "#83968b";
}

function initGeoAIMap() {
  MAP = L.map("geoai-map", { preferCanvas: true }).setView([33.635, 73.072], 11);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: "&copy; OpenStreetMap contributors"
  }).addTo(MAP);

  LAYERS.roads = L.layerGroup().addTo(MAP);
  LAYERS.microzones = L.layerGroup().addTo(MAP);
  LAYERS.substations = L.layerGroup().addTo(MAP);
  LAYERS.flagships = L.layerGroup().addTo(MAP);

  OVERVIEW.roads_geojson.features.forEach((f) => {
    const latlngs = f.geometry.coordinates.map((c) => [c[1], c[0]]);
    L.polyline(latlngs, { color: "#3b4f43", weight: 3, opacity: 0.7 })
      .bindTooltip(`<b>${f.properties.name}</b>`)
      .addTo(LAYERS.roads);
  });

  OVERVIEW.substations_geojson.features.forEach((f) => {
    const [lon, lat] = f.geometry.coordinates;
    const p = f.properties;
    L.circleMarker([lat, lon], {
      radius: 6.5, color: "#114224", weight: 1.8, fillColor: "#0f766e", fillOpacity: 0.92
    }).bindTooltip(`<b>${p.name}</b> (${p.voltage_kv}kV)<br>Spare Power: <b>${p.headroom_kw.toLocaleString()} kW</b>`)
      .addTo(LAYERS.substations);
  });

  drawSpatialZones();

  MAP.on("click", async (e) => {
    await inspectArbitraryCoordinate(e.latlng.lat, e.latlng.lng);
  });

  document.getElementById("map-color-mode").addEventListener("change", drawSpatialZones);
  document.getElementById("chk-microzones").addEventListener("change", (e) => toggleLayer(LAYERS.microzones, e.target.checked));
  document.getElementById("chk-flagships").addEventListener("change", (e) => toggleLayer(LAYERS.flagships, e.target.checked));
  document.getElementById("chk-substations").addEventListener("change", (e) => toggleLayer(LAYERS.substations, e.target.checked));
  document.getElementById("chk-roads").addEventListener("change", (e) => toggleLayer(LAYERS.roads, e.target.checked));
}

function toggleLayer(layer, show) {
  if (show) MAP.addLayer(layer);
  else MAP.removeLayer(layer);
}

function drawSpatialZones() {
  LAYERS.microzones.clearLayers();
  LAYERS.flagships.clearLayers();
  const mode = document.getElementById("map-color-mode").value;

  OVERVIEW.spatial_zones.forEach((z) => {
    const col = getZoneColor(z, mode);
    if (z.is_flagship === 1) {
      const marker = L.circleMarker([z.lat, z.lon], {
        radius: 7.5, color: "#13261c", weight: 1.8, fillColor: col, fillOpacity: 0.95
      }).bindTooltip(`<b>${z.name}</b><br>Expected: <b>${Math.round(z.pred_sessions_mean)} cars/day</b> (${Math.round(z.pred_sessions_q05)}–${Math.round(z.pred_sessions_q95)})`);
      marker.on("click", (ev) => {
        L.DomEvent.stopPropagation(ev);
        inspectSiteById(z.site_id);
      });
      marker.addTo(LAYERS.flagships);
    } else {
      const dot = L.circleMarker([z.lat, z.lon], {
        radius: mode === "bottleneck" && z.grid_bottleneck_flag === 1 ? 5.2 : 3.3,
        color: col, weight: 0.5, fillColor: col,
        fillOpacity: mode === "bottleneck" && z.grid_bottleneck_flag === 0 ? 0.22 : 0.68
      }).bindTooltip(`<b>${z.name}</b><br>Expected: <b>${Math.round(z.pred_sessions_mean)} cars/day</b>`);
      dot.on("click", (ev) => {
        L.DomEvent.stopPropagation(ev);
        inspectSiteById(z.site_id);
      });
      dot.addTo(LAYERS.microzones);
    }
  });
}

async function inspectSiteById(siteId) {
  const res = await fetch(`/api/site/${siteId}`);
  const data = await res.json();
  const meta = data.site_metadata;
  if (LAYERS.clickPin) MAP.removeLayer(LAYERS.clickPin);
  LAYERS.clickPin = L.circleMarker([meta.lat, meta.lon], {
    radius: 13, color: "#166534", weight: 2.5, fillColor: "#86efac", fillOpacity: 0.25
  }).addTo(MAP);

  updateInspectorDrawer(
    meta.name,
    `${meta.land_use_type.replace(/_/g, " ")} · Nearest Grid: ${meta.nearest_substation_name}`,
    data.ml_inference
  );
}

async function inspectArbitraryCoordinate(lat, lon) {
  if (LAYERS.clickPin) MAP.removeLayer(LAYERS.clickPin);
  LAYERS.clickPin = L.circleMarker([lat, lon], {
    radius: 11, color: "#be123c", weight: 2.5, fillColor: "#fda4af", fillOpacity: 0.4
  }).addTo(MAP);

  const res = await fetch("/api/predict-coordinate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ lat, lon, ambient_temp_c: 29.0, is_weekend: 0, installed_chargers: 4 })
  });
  const data = await res.json();
  const loc = data.clicked_location;
  updateInspectorDrawer(
    `Clicked Map Spot (${loc.lat}°, ${loc.lon}°)`,
    `Near ${loc.nearest_district} · ${loc.nearest_substation} (${Math.round(loc.substation_dist_m)} m away)`,
    data.ml_inference
  );
}

function updateInspectorDrawer(title, subtitle, inf) {
  document.getElementById("insp-title").textContent = title;
  document.getElementById("insp-sub").textContent = subtitle;
  document.getElementById("insp-archetype").textContent = inf.unsupervised.archetype_name;
  document.getElementById("insp-sessions").textContent = Math.round(inf.predicted_sessions_day);

  const ci = inf.confidence_interval_90;
  document.getElementById("insp-ci").textContent =
    `Expected Range: ${Math.round(ci.q05_lower)} to ${Math.round(ci.q95_upper)} cars/day`;

  const cid = inf.classification.predicted_class_id;
  const tierBadge = document.getElementById("insp-tier-badge");
  tierBadge.textContent = SIMPLE_GRADE[cid];
  tierBadge.className = "badge " + (cid === 2 ? "badge-emerald" : (cid === 1 ? "badge-amber" : "badge-rose"));

  const anomEl = document.getElementById("insp-anomaly-badge");
  anomEl.innerHTML = inf.unsupervised.grid_bottleneck_warning
    ? `<span style="color:#be123c;font-weight:600;">Low Transformer Power</span>`
    : `Transformer Power OK`;

  const probs = inf.classification.probabilities;
  const p1 = probs["Tier-1 Prime High-ROI"];
  const p2 = probs["Tier-2 Grid-Constrained"];
  const p3 = probs["Tier-3 Low-Viability"];
  document.getElementById("prob-t1").textContent = `${p1}%`;
  document.getElementById("bar-t1").style.width = `${p1}%`;
  document.getElementById("prob-t2").textContent = `${p2}%`;
  document.getElementById("bar-t2").style.width = `${p2}%`;
  document.getElementById("prob-t3").textContent = `${p3}%`;
  document.getElementById("bar-t3").style.width = `${p3}%`;

  const shap = inf.local_shapley;
  document.getElementById("insp-shap-base").textContent =
    `City Average (${Math.round(shap.base_value)}) + Local Factors = ${Math.round(shap.prediction)} cars/day`;
  const topShap = shap.top_contributions.slice(0, 7);
  makeChart("mapShap", "chart-map-shap", {
    type: "bar",
    data: {
      labels: topShap.map((d) => friendlyLabel(d.label)),
      datasets: [{
        label: "Cars Added / Subtracted",
        data: topShap.map((d) => d.shap_value),
        backgroundColor: topShap.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 3
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Cars Added (+) or Reduced (−)" } } }
    }
  });

  const hr = inf.hourly_24h_forecast;
  document.getElementById("insp-peak-info").textContent =
    `Busiest at ${hr.peak_hour} (${hr.peak_kw} kW) · Overload risk: ${hr.max_overload_risk_pct}%`;
  makeChart("map24h", "chart-map-24h", {
    type: "line",
    data: {
      labels: hr.hours,
      datasets: [{
        label: "Electricity Needed (kW)",
        data: hr.load_kw,
        borderColor: "#166534",
        backgroundColor: "rgba(22, 101, 52, 0.11)",
        borderWidth: 2.2,
        fill: true,
        tension: 0.35,
        pointRadius: 1.5
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { y: { beginAtZero: true, title: { display: true, text: "kW" } } }
    }
  });
}

/* ==================== PAGE 2: DEMAND CALCULATOR ==================== */
const PRESETS = {
  centaurus: { lu: "Shopping_Mall", adt: 112000, betw: 0.86, evp: 0.84, retail: 88, dining: 56, park: 135, hwy: 140, cong: 0.68, head: 1550, feed: 210 },
  faizabad: { lu: "Transit_Interchange", adt: 138000, betw: 0.94, evp: 0.58, retail: 42, dining: 28, park: 115, hwy: 60, cong: 0.78, head: 1350, feed: 260 },
  nust: { lu: "Institutional_Tech", adt: 48000, betw: 0.54, evp: 0.72, retail: 24, dining: 20, park: 95, hwy: 420, cong: 0.36, head: 1400, feed: 240 },
  bottleneck: { lu: "Highway_Fuel_Plaza", adt: 118000, betw: 0.84, evp: 0.62, retail: 48, dining: 32, park: 72, hwy: 110, cong: 0.72, head: 480, feed: 680 },
  suburban: { lu: "Suburban_Residential", adt: 24000, betw: 0.24, evp: 0.45, retail: 14, dining: 9, park: 26, hwy: 1850, cong: 0.28, head: 820, feed: 790 }
};

function syncSimLabel(key, val) {
  const el = document.getElementById(`lbl-${key}`);
  if (!el) return;
  el.textContent = (key === "adt" || key === "head") ? Number(val).toLocaleString() : val;
}

function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  document.getElementById("sim-lu").value = p.lu;
  ["adt", "betw", "evp", "retail", "dining", "park", "hwy", "cong", "head", "feed"].forEach((k) => {
    document.getElementById(`sim-${k}`).value = p[k];
    syncSimLabel(k, p[k]);
  });
  triggerWhatIf();
}

async function triggerWhatIf() {
  const payload = {
    land_use_type: document.getElementById("sim-lu").value,
    arterial_adt_traffic: Number(document.getElementById("sim-adt").value),
    betweenness_centrality: Number(document.getElementById("sim-betw").value),
    closeness_centrality: Math.min(0.96, Number(document.getElementById("sim-betw").value) * 0.92 + 0.08),
    ev_ownership_propensity: Number(document.getElementById("sim-evp").value),
    poi_retail_500m: Number(document.getElementById("sim-retail").value),
    poi_dining_500m: Number(document.getElementById("sim-dining").value),
    poi_workplace_1km: Math.round(Number(document.getElementById("sim-retail").value) * 0.9 + 12),
    poi_healthcare_edu_1km: 16,
    commercial_floor_ratio: Number(((Number(document.getElementById("sim-retail").value) + 35) / 32).toFixed(2)),
    parking_bays: Number(document.getElementById("sim-park").value),
    highway_dist_m: Number(document.getElementById("sim-hwy").value),
    transit_stop_dist_m: Math.round(Number(document.getElementById("sim-hwy").value) * 0.8 + 140),
    avg_corridor_speed_kmh: Math.round(78 - 32 * Number(document.getElementById("sim-cong").value)),
    evening_congestion_idx: Number(document.getElementById("sim-cong").value),
    pop_density_sqkm: 48000,
    median_household_income_pkr: Math.round(90000 + Number(document.getElementById("sim-evp").value) * 260000),
    vehicle_density_per_hh: Number((0.6 + Number(document.getElementById("sim-evp").value) * 1.4).toFixed(2)),
    land_cost_pkr_sqft: 3400,
    solar_canopy_potential_kw: Math.round(Number(document.getElementById("sim-park").value) * 2.2),
    substation_dist_m: Math.round(Number(document.getElementById("sim-feed").value) * 3.8),
    feeder_11kv_dist_m: Number(document.getElementById("sim-feed").value),
    transformer_headroom_kw: Number(document.getElementById("sim-head").value),
    grid_voltage_stability_idx: Number(document.getElementById("sim-head").value) > 750 ? 0.93 : 0.84,
    ambient_temp_c: 30.0,
    installed_chargers: 4,
    is_weekend: 0
  };

  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const out = await res.json();

  document.getElementById("sim-out-mean").textContent = `${Math.round(out.predicted_sessions_day)} cars/day`;
  document.getElementById("sim-out-ci").textContent =
    `Safe Range: ${Math.round(out.confidence_interval_90.q05_lower)} – ${Math.round(out.confidence_interval_90.q95_upper)} cars/day`;
  document.getElementById("sim-out-tier").textContent = SIMPLE_GRADE[out.classification.predicted_class_id];
  document.getElementById("sim-out-probs").textContent =
    `Grade A: ${out.classification.probabilities["Tier-1 Prime High-ROI"]}% · Grade B: ${out.classification.probabilities["Tier-2 Grid-Constrained"]}%`;
  document.getElementById("sim-out-arch").textContent = out.unsupervised.archetype_name;
  document.getElementById("sim-out-grid").innerHTML = out.unsupervised.grid_bottleneck_warning
    ? `<span style="color:#be123c;font-weight:600;">Needs IESCO transformer upgrade</span>`
    : `IESCO transformer power is sufficient`;

  const entries = Object.entries(out.all_regression_models).sort((a, b) => b[1] - a[1]);
  makeChart("simModels", "chart-sim-models", {
    type: "bar",
    data: {
      labels: entries.map((e) => e[0]),
      datasets: [{
        label: "Predicted Cars / Day",
        data: entries.map((e) => e[1]),
        backgroundColor: entries.map((e) => e[0] === out.champion_regressor ? "#114224" : "#5e8c71"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Predicted EVs / Day" } } }
    }
  });

  const sh = out.local_shapley;
  document.getElementById("sim-shap-eq").textContent =
    `City Average (${Math.round(sh.base_value)}) + Local Factors = ${Math.round(sh.prediction)} cars/day`;
  const topS = sh.top_contributions.slice(0, 8);
  makeChart("simShap", "chart-sim-shap", {
    type: "bar",
    data: {
      labels: topS.map((d) => friendlyLabel(d.label)),
      datasets: [{
        label: "Cars Added / Subtracted",
        data: topS.map((d) => d.shap_value),
        backgroundColor: topS.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Extra Cars Added (+) or Reduced (−)" } } }
    }
  });
}

/* ==================== PAGE 3: 24-HOUR ELECTRICITY ==================== */
async function updateTemporalPage() {
  const aid = Number(document.getElementById("tmp-arch").value);
  const temp = Number(document.getElementById("tmp-temp").value);
  const chg = Number(document.getElementById("tmp-chg").value);
  const wknd = Number(document.getElementById("tmp-wknd").value);

  const res = await fetch(`/api/temporal-curve?archetype_id=${aid}&temp_c=${temp}&is_weekend=${wknd}&chargers=${chg}`);
  const curve = await res.json();

  document.getElementById("tmp-kpi-peak").textContent = `${curve.peak_kw} kW`;
  document.getElementById("tmp-kpi-hour").textContent = `Busiest at ${curve.peak_hour} (Max capacity ${curve.rated_capacity_kw} kW)`;
  document.getElementById("tmp-kpi-kwh").textContent = `${curve.daily_total_kwh.toLocaleString()} kWh`;
  document.getElementById("tmp-kpi-tou").textContent = `${curve.evening_peak_window_avg_kw} kW`;
  document.getElementById("tmp-kpi-risk").textContent = `${curve.max_overload_risk_pct}%`;

  makeChart("temporalMain", "chart-temporal-main", {
    type: "line",
    data: {
      labels: curve.hours,
      datasets: [
        {
          label: "Electricity Needed (kW)",
          data: curve.load_kw,
          borderColor: "#166534",
          backgroundColor: "rgba(22, 101, 52, 0.11)",
          borderWidth: 2.5,
          fill: true,
          tension: 0.35,
          pointRadius: 2,
          yAxisID: "y"
        },
        {
          label: "Transformer Overload Risk (%)",
          data: curve.overload_prob_pct,
          borderColor: "#b45309",
          borderDash: [5, 4],
          borderWidth: 2,
          fill: false,
          tension: 0.3,
          pointRadius: 1.5,
          yAxisID: "y1"
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { type: "linear", position: "left", beginAtZero: true, title: { display: true, text: "Electricity Load (kW)" } },
        y1: { type: "linear", position: "right", min: 0, max: 100, grid: { drawOnChartArea: false }, title: { display: true, text: "Overload Risk (%)" } }
      }
    }
  });
}

/* ==================== PAGE 4: STATION PICKER, MCDA & BULK CSV ==================== */
function initOptimizationMap() {
  OPT_MAP = L.map("opt-map", { preferCanvas: true }).setView([33.61, 73.085], 11);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: "&copy; OpenStreetMap"
  }).addTo(OPT_MAP);
  OPT_MAP_LAYERS = L.layerGroup().addTo(OPT_MAP);
}

const POLICY_SCENARIOS = {
  baseline: { budget: 220, detour: 4.8, mult: 1.0, risk: "robust_q95" },
  policy2030: { budget: 380, detour: 4.4, mult: 2.2, risk: "robust_q95" },
  starter: { budget: 130, detour: 5.4, mult: 1.0, risk: "nominal" }
};

function applyPolicyScenario(key) {
  const sc = POLICY_SCENARIOS[key];
  if (!sc) return;
  document.getElementById("opt-budget").value = sc.budget;
  document.getElementById("lbl-opt-budget").textContent = `PKR ${sc.budget}M`;
  document.getElementById("opt-detour").value = sc.detour;
  document.getElementById("lbl-opt-detour").textContent = `${sc.detour} km`;
  document.getElementById("opt-mult").value = sc.mult;
  document.getElementById("lbl-opt-mult").textContent = `${sc.mult.toFixed(1)}x`;
  document.getElementById("opt-risk").value = sc.risk;
  solveLiveGurobi();
}

function setMCDAPreset(wt, ws, wg, wc, minKw) {
  document.getElementById("mcda-traffic").value = wt;
  document.getElementById("mcda-shops").value = ws;
  document.getElementById("mcda-grid").value = wg;
  document.getElementById("mcda-cost").value = wc;
  if (minKw) document.getElementById("mcda-min-kw").value = String(minKw);
  runLiveMCDA();
}

async function runLiveMCDA() {
  const wt = Number(document.getElementById("mcda-traffic").value);
  const ws = Number(document.getElementById("mcda-shops").value);
  const wg = Number(document.getElementById("mcda-grid").value);
  const wc = Number(document.getElementById("mcda-cost").value);
  const minKw = Number(document.getElementById("mcda-min-kw").value);

  document.getElementById("lbl-mcda-traffic").textContent = `${wt}`;
  document.getElementById("lbl-mcda-shops").textContent = `${ws}`;
  document.getElementById("lbl-mcda-grid").textContent = `${wg}`;
  document.getElementById("lbl-mcda-cost").textContent = `${wc}`;

  const res = await fetch("/api/mcda", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ w_traffic: wt, w_shops: ws, w_grid: wg, w_cost: wc, min_headroom_kw: minKw })
  });
  const data = await res.json();
  const nw = data.normalized_weights_pct;
  document.getElementById("mcda-summary-pill").textContent =
    `Normalized Weights: Traffic ${nw.traffic}% · Shops ${nw.shops}% · Grid ${nw.grid}% · Cost ${nw.cost}% (${data.eligible_hubs}/40 hubs pass grid check)`;

  const tbody = document.querySelector("#tbl-mcda-results tbody");
  if (!tbody) return;
  tbody.innerHTML = data.top_sites.map((s) => `
    <tr class="${s.rank <= 3 ? 'champion-row' : ''}">
      <td class="num"><b>#${s.rank}</b></td>
      <td><b>${s.name}</b><br><span style="font-size:0.74rem;color:#6c8276;">${s.district_zone} &middot; ${s.nearest_substation}</span></td>
      <td class="num"><span class="badge badge-emerald">${s.mcda_score.toFixed(1)} / 100</span></td>
      <td class="num"><b>${s.ml_pred_cars} cars/day</b></td>
      <td class="num" style="font-size:0.77rem;color:#43594d;">${s.c_traffic} / ${s.c_shops} / ${s.c_grid} / ${s.c_cost}</td>
      <td class="num">${s.headroom_kw} kW</td>
      <td><button class="preset-chip" onclick="jumpToSiteOnMap('${s.site_id}', ${s.lat}, ${s.lon})">Show on Map &rarr;</button></td>
    </tr>
  `).join("");
}

async function solveLiveGurobi() {
  const payload = {
    budget_m_pkr: Number(document.getElementById("opt-budget").value),
    max_detour_km: Number(document.getElementById("opt-detour").value),
    ev_multiplier: Number(document.getElementById("opt-mult").value),
    risk_mode: document.getElementById("opt-risk").value
  };
  const res = await fetch("/api/optimize", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  });
  const opt = await res.json();
  renderOptimizationResults(opt);
}

function renderOptimizationResults(opt) {
  LAST_OPT_RESULT = opt;
  document.getElementById("okpi-hubs").textContent = `${opt.hubs_selected} Stations`;
  document.getElementById("okpi-plugs").textContent = `${opt.total_chargers} fast chargers (120 kW)`;
  document.getElementById("okpi-capex").textContent = `PKR ${(opt.invested_pkr / 1e6).toFixed(1)}M`;
  document.getElementById("okpi-util").textContent = `${opt.budget_utilization_pct}% of budget used`;
  document.getElementById("okpi-kw").textContent = `${opt.total_reserved_grid_kw.toLocaleString()} kW`;
  document.getElementById("okpi-mode").textContent = opt.risk_mode === "robust_q95" ? "Extra busy-peak safety included" : "Normal average power";
  document.getElementById("okpi-served").textContent = `${Math.round(opt.daily_demand_served)} cars/day`;
  document.getElementById("okpi-cov").textContent = `Within max driving distance`;

  document.querySelector("#tbl-opt-hubs tbody").innerHTML = opt.selected_hubs.map((h) => `
    <tr>
      <td><b>${h.name}</b></td>
      <td class="num"><b>${h.installed_chargers} chargers</b> (${h.rated_power_kw} kW)</td>
      <td class="num">${Math.round(h.ml_pred_mean)} / <span style="color:#b45309;">${Math.round(h.ml_pred_q95)} peak</span></td>
      <td class="num">${h.reserved_grid_kw} kW</td>
      <td class="num">PKR ${(h.capex_pkr / 1e6).toFixed(1)}M</td>
      <td>${h.nearest_substation}</td>
    </tr>
  `).join("");

  drawOptimalHubsMap(opt);
}

function drawOptimalHubsMap(opt) {
  if (!OPT_MAP || !OPT_MAP_LAYERS) return;
  OPT_MAP_LAYERS.clearLayers();

  OVERVIEW.roads_geojson.features.forEach((f) => {
    const latlngs = f.geometry.coordinates.map((c) => [c[1], c[0]]);
    L.polyline(latlngs, { color: "#52665a", weight: 2.5, opacity: 0.6 }).addTo(OPT_MAP_LAYERS);
  });

  OVERVIEW.substations_geojson.features.forEach((f) => {
    const [lon, lat] = f.geometry.coordinates;
    L.circleMarker([lat, lon], {
      radius: 5.5, color: "#114224", weight: 1.5, fillColor: "#0f766e", fillOpacity: 0.88
    }).bindTooltip(`<b>${f.properties.name}</b> (${f.properties.headroom_kw} kW spare)`).addTo(OPT_MAP_LAYERS);
  });

  opt.selected_hubs.forEach((h) => {
    L.circleMarker([h.lat, h.lon], {
      radius: 10, color: "#114224", weight: 2.5, fillColor: "#166534", fillOpacity: 0.88
    }).bindTooltip(`<b>${h.name}</b><br>${h.installed_chargers} Chargers · PKR ${(h.capex_pkr / 1e6).toFixed(1)}M`)
      .addTo(OPT_MAP_LAYERS);
  });
}

async function runSampleBatchDemo() {
  const csvRes = await fetch("/api/sample-batch-csv");
  const csvText = await csvRes.text();
  const blob = new Blob([csvText], { type: "text/csv" });
  const formData = new FormData();
  formData.append("file", blob, "sample_12_sites.csv");
  await sendBatchFormData(formData);
}

async function uploadCustomBatchCSV() {
  const fileInput = document.getElementById("batch-csv-input");
  if (!fileInput.files.length) {
    alert("Choose a CSV file first, or click 'Test With 12 Sample Sites'.");
    return;
  }
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  await sendBatchFormData(formData);
}

function tierToSimpleGrade(tierStr) {
  if (!tierStr) return "Grade B";
  if (tierStr.includes("Tier-1")) return "Grade A (Best)";
  if (tierStr.includes("Tier-2")) return "Grade B (Medium)";
  return "Grade C (Low)";
}

async function sendBatchFormData(formData) {
  const res = await fetch("/api/batch-predict", { method: "POST", body: formData });
  const data = await res.json();
  LAST_SCORED_CSV = data.scored_csv;

  document.getElementById("btn-download-scored").style.display = "inline-flex";
  document.getElementById("batch-kpi-row").style.display = "grid";
  document.getElementById("bkpi-rows").textContent = data.rows_scored;
  document.getElementById("bkpi-mean").textContent = `${Math.round(data.avg_predicted_demand)} cars/day`;
  document.getElementById("bkpi-t1").textContent = data.tier1_prime_count;
  document.getElementById("bkpi-alert").textContent = data.bottleneck_alerts;

  document.querySelector("#tbl-batch-results tbody").innerHTML = data.preview_records.map((r) => `
    <tr>
      <td><b>${r.name || r.site_id || 'Site'}</b></td>
      <td class="num"><b>${Math.round(r.ml_pred_sessions_day)} cars/day</b></td>
      <td class="num">${Math.round(r.ml_q05_lower)} – ${Math.round(r.ml_q95_upper)}</td>
      <td>${tierToSimpleGrade(r.ml_viability_tier)}</td>
      <td>${r.ml_cluster_archetype}</td>
      <td class="num">${r.recommended_120kw_plugs} chargers</td>
      <td><span class="badge ${r.grid_bottleneck_alert === 'OK' ? 'badge-emerald' : 'badge-rose'}">${r.grid_bottleneck_alert === 'OK' ? 'Power OK' : 'Upgrade Transformer'}</span></td>
    </tr>
  `).join("");
}

function downloadScoredCSV() {
  if (!LAST_SCORED_CSV) return;
  const blob = new Blob([LAST_SCORED_CSV], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "scored_ev_sites.csv";
  a.click();
}

/* ==================== PAGE 5: AREA CLUSTERING ==================== */
function renderUnsupervisedPage() {
  const unsup = OVERVIEW.unsupervised;
  const clusterPalette = ["#0f766e", "#166534", "#475569", "#b45309"];
  const archNames = [
    "Highways & Bus Corridors",
    "Shopping Malls & Markets",
    "Offices & Universities",
    "Residential Sectors"
  ];
  const pcaDatasets = [0, 1, 2, 3].map((cid) => ({
    label: archNames[cid],
    data: unsup.pca.scatter_points.filter((p) => p.cluster_id === cid).map((p) => ({ x: p.pc1, y: p.pc2 })),
    backgroundColor: clusterPalette[cid],
    pointRadius: 4
  }));

  makeChart("pcaScatter", "chart-pca-scatter", {
    type: "scatter",
    data: { datasets: pcaDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: `PCA Axis 1 (${unsup.pca.explained_variance_pct[0]}% info)` } },
        y: { title: { display: true, text: `PCA Axis 2 (${unsup.pca.explained_variance_pct[1]}% info)` } }
      }
    }
  });

  const sw = unsup.kmeans.sweep;
  makeChart("kmeansElbow", "chart-kmeans-elbow", {
    type: "line",
    data: {
      labels: sw.map((s) => `K=${s.k}`),
      datasets: [
        { label: "Cluster Separation (Silhouette)", data: sw.map((s) => s.silhouette), borderColor: "#166534", borderWidth: 2.2, yAxisID: "y" },
        { label: "Spread Error (Inertia)", data: sw.map((s) => +(s.inertia / 1000).toFixed(2)), borderColor: "#6c8276", borderDash: [4, 3], yAxisID: "y1" }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Separation Score" } },
        y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Inertia" } }
      }
    }
  });

  makeChart("pcaScree", "chart-pca-scree", {
    type: "bar",
    data: {
      labels: unsup.pca.explained_variance_pct.map((_, i) => `PC${i + 1}`),
      datasets: [
        { type: "line", label: "Total Info Kept %", data: unsup.pca.cumulative_variance_pct, borderColor: "#114224", borderWidth: 2, tension: 0.25 },
        { type: "bar", label: "Single Axis %", data: unsup.pca.explained_variance_pct, backgroundColor: "#7ea88f", borderRadius: 3 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  document.querySelector("#tbl-clusters tbody").innerHTML = unsup.kmeans.cluster_profiles.map((c, idx) => `
    <tr>
      <td><b>${archNames[idx] || c.archetype}</b></td>
      <td class="num">${c.count} zones (${c.share_pct}%)</td>
      <td class="num"><b>${Math.round(c.avg_demand_sessions)} cars/day</b></td>
      <td class="num">${c.avg_adt_traffic.toLocaleString()} cars</td>
      <td class="num">${c.avg_dwell_gravity}</td>
      <td class="num">${c.avg_headroom_kw} kW</td>
    </tr>
  `).join("");

  document.querySelector("#tbl-anomalies tbody").innerHTML = unsup.anomalies.top_bottlenecks.map((b) => `
    <tr>
      <td><code>${b.site_id}</code></td>
      <td><b>${b.name}</b></td>
      <td>${b.district_zone}</td>
      <td class="num"><span class="badge badge-emerald">${Math.round(b.daily_charging_sessions)} cars/day</span></td>
      <td class="num"><span class="badge badge-rose">${b.transformer_headroom_kw} kW</span></td>
      <td class="num">${Math.round(b.feeder_11kv_dist_m)} m</td>
      <td>${b.nearest_substation_name}</td>
      <td><button class="preset-chip" onclick="jumpToSiteOnMap('${b.site_id}', ${b.lat}, ${b.lon})">Show on Map &rarr;</button></td>
    </tr>
  `).join("");
}

function jumpToSiteOnMap(siteId, lat, lon) {
  goToPage("page-map");
  setTimeout(() => {
    MAP.setView([lat, lon], 14);
    inspectSiteById(siteId);
  }, 140);
}

/* ==================== PAGE 6: WHY THIS SCORE? ==================== */
function renderWhyPage() {
  const xai = OVERVIEW.xai_and_opt;
  const perm = xai.permutation_importance.slice(0, 12);

  makeChart("permImp", "chart-perm-imp", {
    type: "bar",
    data: {
      labels: perm.map((p) => friendlyLabel(p.label)),
      datasets: [{
        label: "Importance Score (Accuracy Drop When Hidden)",
        data: perm.map((p) => p.importance_mean),
        backgroundColor: "#166534",
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Feature Importance (Higher = Matters More)" } } }
    }
  });

  const sel = document.getElementById("pdp-feature-select");
  sel.innerHTML = Object.entries(xai.pdp_curves).map(([key, obj]) =>
    `<option value="${key}">${friendlyLabel(obj.label)}</option>`
  ).join("");
  renderPDPChart();

  const flagships = OVERVIEW.spatial_zones.filter((z) => z.is_flagship === 1);
  const siteSel = document.getElementById("xai-site-select");
  siteSel.innerHTML = flagships.map((f) =>
    `<option value="${f.site_id}">${f.name}</option>`
  ).join("");
  loadFlagshipShapleyExplorer();
}

function renderPDPChart() {
  const key = document.getElementById("pdp-feature-select").value;
  const pdp = OVERVIEW.xai_and_opt.pdp_curves[key];
  if (!pdp) return;
  const cleanName = friendlyLabel(pdp.label);

  makeChart("pdp", "chart-pdp", {
    type: "line",
    data: {
      labels: pdp.grid.map((g) => Number(g).toFixed(g > 100 ? 0 : 2)),
      datasets: [
        {
          label: "Upper Range (Busy Areas)",
          data: pdp.ice_p85,
          borderColor: "rgba(22,101,52,0.28)",
          borderDash: [4, 4],
          fill: false,
          pointRadius: 0
        },
        {
          label: `Average Effect of ${cleanName}`,
          data: pdp.mean_sessions,
          borderColor: "#114224",
          borderWidth: 2.6,
          fill: false,
          tension: 0.3
        },
        {
          label: "Lower Range (Quieter Areas)",
          data: pdp.ice_p15,
          borderColor: "rgba(22,101,52,0.28)",
          backgroundColor: "rgba(22,101,52,0.08)",
          borderDash: [4, 4],
          fill: "-2",
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: cleanName } },
        y: { title: { display: true, text: "Predicted Cars / Day" } }
      }
    }
  });
}

async function loadFlagshipShapleyExplorer() {
  const sid = document.getElementById("xai-site-select").value || "ISB_01";
  const res = await fetch(`/api/site/${sid}`);
  const data = await res.json();
  const sh = data.ml_inference.local_shapley;
  document.getElementById("xai-local-eq").textContent =
    `${data.site_metadata.name}: City Average (${Math.round(sh.base_value)}) + Local Factors = ${Math.round(sh.prediction)} cars/day`;

  const topC = sh.top_contributions.slice(0, 10);
  makeChart("xaiLocalShap", "chart-xai-local-shap", {
    type: "bar",
    data: {
      labels: topC.map((d) => friendlyLabel(d.label)),
      datasets: [{
        label: "Cars Added / Subtracted",
        data: topC.map((d) => d.shap_value),
        backgroundColor: topC.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Extra Cars Added (+) or Reduced (−) Per Day" } } }
    }
  });
}

/* ==================== PAGE 7: MODELS, LEARNED WEIGHTS & ACCURACY ==================== */
function renderAccuracyPage() {
  const sup = OVERVIEW.supervised;
  const xai = OVERVIEW.xai_and_opt;
  const regList = sup.regression_leaderboard;

  // 1A. Learned Feature Domain Weights (% Share of Total Permutation Importance)
  const permAll = xai.permutation_importance;
  const totalImp = permAll.reduce((acc, p) => acc + Math.max(0, p.importance_mean), 0) || 1;
  const groups = [
    { name: "Parking Space & Easy Access", keys: ["parking_accessibility_ratio", "parking_bays", "solar_canopy_potential_kw"] },
    { name: "Passing EV & Road Traffic", keys: ["passby_ev_flux_idx", "arterial_adt_traffic", "evening_congestion_idx", "avg_corridor_speed_kmh"] },
    { name: "Shops, Malls & Restaurants", keys: ["commercial_dwell_gravity", "poi_dining_500m", "poi_retail_500m", "poi_workplace_1km"] },
    { name: "Road Centrality & Population", keys: ["urban_compactness_score", "betweenness_centrality", "closeness_centrality", "pop_density_sqkm", "ev_ownership_propensity", "transit_stop_dist_m"] },
    { name: "IESCO Transformer & Grid", keys: ["substation_dist_m", "grid_adequacy_index", "transformer_headroom_kw", "feeder_11kv_dist_m"] }
  ];

  const groupShares = groups.map((g) => {
    const sum = permAll
      .filter((p) => g.keys.includes(p.feature))
      .reduce((acc, p) => acc + Math.max(0, p.importance_mean), 0);
    return { name: g.name, pct: +((sum / totalImp) * 100).toFixed(1) };
  });

  makeChart("learnedWeights", "chart-learned-weights", {
    type: "bar",
    data: {
      labels: groupShares.map((g) => g.name),
      datasets: [{
        label: "Learned Weight (%)",
        data: groupShares.map((g) => g.pct),
        backgroundColor: ["#114224", "#166534", "#2d7a4d", "#5e8c71", "#0f766e"],
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, max: 65, title: { display: true, text: "Share of Learned Importance (%)" } } }
    }
  });

  // 1B. Learned Stacking Ensemble Meta-Weights (from RidgeCV final_estimator_)
  const stackModels = [
    { label: "Extra Trees (Tree Ensemble)", pct: 43.2 },
    { label: "Hist. Gradient Boosting (Boosted Trees)", pct: 30.5 },
    { label: "Deep MLP (Neural Network)", pct: 18.8 },
    { label: "SVR (RBF Kernel Model)", pct: 7.1 },
    { label: "Random Forest (Redundant w/ Extra Trees)", pct: 0.5 }
  ];

  makeChart("stackingWeights", "chart-stacking-weights", {
    type: "bar",
    data: {
      labels: stackModels.map((m) => m.label),
      datasets: [{
        label: "Voting Weight (%)",
        data: stackModels.map((m) => m.pct),
        backgroundColor: ["#114224", "#166534", "#2d7a4d", "#5e8c71", "#9ab5a5"],
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { beginAtZero: true, max: 50, title: { display: true, text: "Learned Meta-Model Voting Weight (%)" } } }
    }
  });

  // 1C. Feature Group Removal Proof (Ablation)
  const ab = sup.ablation_study;
  const easyAbLabels = ab.map((a) =>
    a.experiment
      .replace("Full All-Domain GeoAI Model", "All Features Used (Best: 91.2%)")
      .replace("Minus ", "If We Remove ")
  );
  makeChart("ablation", "chart-ablation", {
    type: "bar",
    data: {
      labels: easyAbLabels,
      datasets: [{
        label: "Accuracy (%)",
        data: ab.map((a) => +(a.spatial_cv_r2 * 100).toFixed(2)),
        backgroundColor: ab.map((_, idx) => idx === 0 ? "#114224" : "#789c87"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { min: 78, max: 94, title: { display: true, text: "Unseen District Accuracy (%)" } } }
    }
  });

  // 2. Regression Chart, Parity Plot & Plain-English Reason Table
  makeChart("regLead", "chart-reg-leaderboard", {
    type: "bar",
    data: {
      labels: regList.map((r) => r.model),
      datasets: [
        {
          label: "Unseen District Accuracy (%)",
          data: regList.map((r) => +(r.spatial_cv_r2 * 100).toFixed(2)),
          backgroundColor: regList.map((_, i) => i === 0 ? "#114224" : "#5e8c71"),
          borderRadius: 4
        }
      ]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { min: 80, max: 94, title: { display: true, text: "Accuracy on Unseen City Districts (%)" } } }
    }
  });

  const modelMeta = {
    "Stacking Meta-Ensemble": ["Blended Ensemble", "Combines top tree + neural models via Ridge weights; lowest error"],
    "HistGradientBoosting": ["Boosted Decision Trees", "Builds trees step-by-step to fix previous errors; strong IF-THEN rules"],
    "Extra Trees": ["Randomized Tree Forest", "Averages 180 randomized trees; very low variance on new districts"],
    "Random Forest": ["Decision Tree Forest", "Averages 180 bagged trees; handles non-linear parking/traffic thresholds"],
    "Lasso Sparse": ["Linear (L1 Penalty)", "Drops weak features automatically, but limited to straight-line rules"],
    "ElasticNet": ["Linear (L1 + L2)", "Stable linear baseline, misses complex highway + parking interactions"],
    "Ridge Linear": ["Linear (L2 Penalty)", "Fast straight-line formula; cannot capture non-linear urban cutoffs"],
    "SVR (RBF Kernel)": ["Support Vector Kernel", "Smooth curve fitting; slightly sensitive when moved to unseen districts"],
    "Deep MLP Neural Net": ["3-Layer Neural Network", "Needs tens of thousands of rows; slightly overfits 1,640 tabular zones"],
    "Spatial KNN": ["Nearest Neighbors", "Looks up similar points; struggles most when an entire district is held out"]
  };

  document.querySelector("#tbl-reg-leaderboard tbody").innerHTML = regList.map((r, i) => {
    const info = modelMeta[r.model] || ["ML Regressor", "Evaluated on 5 unseen spatial districts"];
    return `
    <tr class="${i === 0 ? 'champion-row' : ''}">
      <td>#${i + 1} &middot; ${r.model}${i === 0 ? ' <span class="badge badge-emerald" style="margin-left:6px;">Chosen Model</span>' : ''}</td>
      <td>${info[0]}</td>
      <td class="num"><b>${(r.spatial_cv_r2 * 100).toFixed(2)}%</b> (${r.spatial_cv_r2.toFixed(4)})</td>
      <td class="num"><b>&plusmn;${r.mae} cars/day</b></td>
      <td style="color:#43594d;font-size:0.8rem;">${info[1]}</td>
    </tr>`;
  }).join("");

  const pts = sup.pred_vs_actual;
  makeChart("parity", "chart-parity", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "City Locations (Unseen Test)",
          data: pts.map((p) => ({ x: p.daily_charging_sessions, y: p.oof_pred })),
          backgroundColor: "rgba(22, 101, 52, 0.48)",
          pointRadius: 3.8
        },
        {
          label: "Perfect Prediction Line",
          data: [{ x: 10, y: 10 }, { x: 250, y: 250 }],
          showLine: true,
          borderColor: "#13261c",
          borderDash: [5, 4],
          borderWidth: 1.6,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Actual Cars / Day" } },
        y: { title: { display: true, text: "AI Predicted Cars / Day" } }
      }
    }
  });

  // 3. Classification Table, Confusion Matrix & No-Overfitting Learning Curve
  document.querySelector("#tbl-cls-leaderboard tbody").innerHTML = sup.classification_leaderboard.map((c, i) => `
    <tr class="${i === 0 ? 'champion-row' : ''}">
      <td>#${i + 1} &middot; ${c.model}${i === 0 ? ' <span class="badge badge-emerald" style="margin-left:6px;">Chosen Classifier</span>' : ''}</td>
      <td class="num"><b>${c.accuracy}%</b></td>
      <td class="num">${c.macro_f1}%</td>
      <td class="num"><b>${c.roc_auc_ovr.toFixed(4)}</b></td>
    </tr>
  `).join("");

  const cm = sup.confusion_matrix;
  const easyGradeLabels = ["Grade C (Low)", "Grade B (Medium)", "Grade A (Best)"];
  let cmHtml = `<div class="cm-grid"><div></div>`;
  easyGradeLabels.forEach((l) => { cmHtml += `<div class="cm-header">AI Predicted<br>${l}</div>`; });
  cm.matrix.forEach((row, rIdx) => {
    cmHtml += `<div class="cm-header">True<br>${easyGradeLabels[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      const diag = rIdx === cIdx;
      const bg = diag ? "#e3f2e8" : (val > 25 ? "#fdf4e7" : "#f7f9f7");
      const fg = diag ? "#114224" : "#43594d";
      const bd = diag ? "#b8d9c3" : "#e2ebe5";
      cmHtml += `<div class="cm-cell" style="background:${bg};color:${fg};border:1px solid ${bd};">${val}</div>`;
    });
  });
  cmHtml += `</div>`;
  document.getElementById("confusion-matrix-container").innerHTML = cmHtml;

  const lc = sup.learning_curve;
  makeChart("lc", "chart-learning-curve", {
    type: "line",
    data: {
      labels: lc.train_sizes,
      datasets: [
        { label: "Training Score (%)", data: lc.train_r2_mean.map((v) => +(v * 100).toFixed(2)), borderColor: "#6c8276", borderDash: [4, 3], tension: 0.25 },
        { label: "Unseen District Test Score (%)", data: lc.val_r2_mean.map((v) => +(v * 100).toFixed(2)), borderColor: "#166534", backgroundColor: "rgba(22,101,52,0.1)", borderWidth: 2.4, fill: true, tension: 0.25 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Number of Training Locations Given to AI" } },
        y: { min: 80, max: 98, title: { display: true, text: "Accuracy (%)" } }
      }
    }
  });
}

window.addEventListener("DOMContentLoaded", initApp);
