/*
 * TwinCities EV — Spatial ML & Grid Workbench
 * Multi-Page Client Controller (Editorial Botanical Theme)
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
  "page-optimization",
  "page-batch",
  "page-unsupervised",
  "page-xai",
  "page-regression",
  "page-classification",
  "page-diagnostics",
  "page-overview"
];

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
    if (pageId === "page-optimization" && OPT_MAP) {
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
    Object.values(CHARTS).forEach((c) => {
      if (c && typeof c.resize === "function") c.resize();
    });
  }, 60);
}

/* ==================== BOOT ==================== */
async function initApp() {
  const res = await fetch("/api/overview");
  OVERVIEW = await res.json();

  populateOverviewPage();
  initGeoAIMap();
  initOptimizationMap();
  await inspectSiteById("ISB_01");

  renderRegressionPage();
  renderClassificationPage();
  renderDiagnosticsPage();
  renderUnsupervisedPage();
  renderXAIPage();
  renderOptimizationResults(OVERVIEW.xai_and_opt.optimization_benchmarks.robust_q95_220m);
  await triggerWhatIf();
  await updateTemporalPage();

  const hash = (window.location.hash || "").replace("#", "");
  if (PAGE_ORDER.includes(hash)) {
    goToPage(hash);
  } else {
    goToPage("page-map");
  }
}

/* ==================== PAGE 1: OVERVIEW ==================== */
function populateOverviewPage() {
  const sup = OVERVIEW.supervised;
  const unsup = OVERVIEW.unsupervised;

  document.getElementById("kpi-zones").textContent = `${OVERVIEW.project.total_spatial_zones.toLocaleString()} Zones`;
  const topReg = sup.regression_leaderboard[0];
  document.getElementById("kpi-r2").textContent = `R² ${topReg.spatial_cv_r2.toFixed(4)}`;
  document.getElementById("kpi-reg-name").textContent = `${topReg.model} · MAE ${topReg.mae} sessions/day`;

  const topCls = sup.classification_leaderboard[0];
  document.getElementById("kpi-auc").textContent = `AUC ${topCls.roc_auc_ovr.toFixed(4)}`;
  document.getElementById("kpi-cls-name").textContent = `${topCls.model} · ${topCls.accuracy}% accuracy`;

  document.getElementById("kpi-picp").textContent = `${sup.uncertainty_metrics.empirical_picp_pct}%`;
  document.getElementById("kpi-mpiw").textContent = `90% target · half-width ±${(sup.uncertainty_metrics.mean_interval_width_sessions / 2).toFixed(1)} sess/d`;

  document.getElementById("kpi-hr-r2").textContent = `R² ${sup.temporal_hourly_metrics.test_r2.toFixed(4)}`;
  document.getElementById("kpi-hr-auc").textContent = `Feeder overload alert AUC = ${sup.temporal_hourly_metrics.overload_alert_roc_auc}`;
  document.getElementById("kpi-anomalies").textContent = `${unsup.anomalies.total_grid_bottlenecks} Sites`;
}

/* ==================== PAGE 2: SPATIAL MAP ==================== */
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
      .bindTooltip(`<b>${f.properties.name}</b> (${f.properties.type})`)
      .addTo(LAYERS.roads);
  });

  OVERVIEW.substations_geojson.features.forEach((f) => {
    const [lon, lat] = f.geometry.coordinates;
    const p = f.properties;
    L.circleMarker([lat, lon], {
      radius: 6.5, color: "#114224", weight: 1.8, fillColor: "#0f766e", fillOpacity: 0.92
    }).bindTooltip(`<b>${p.name}</b> (${p.voltage_kv}kV)<br>Headroom: <b>${p.headroom_kw.toLocaleString()} kW</b>`)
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
      }).bindTooltip(`<b>${z.name}</b><br>Demand: <b>${z.pred_sessions_mean}</b> [${z.pred_sessions_q05}–${z.pred_sessions_q95}] sess/d`);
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
      }).bindTooltip(`<b>${z.name}</b><br>Demand: <b>${z.pred_sessions_mean}</b> sess/d`);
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
    `${meta.site_id} · ${meta.land_use_type.replace(/_/g, " ")} · ${meta.nearest_substation_name}`,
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
    `Selected Point (${loc.lat}°, ${loc.lon}°)`,
    `${loc.nearest_district} · ${loc.nearest_substation} (${loc.substation_dist_m} m)`,
    data.ml_inference
  );
}

function updateInspectorDrawer(title, subtitle, inf) {
  document.getElementById("insp-title").textContent = title;
  document.getElementById("insp-sub").textContent = subtitle;
  document.getElementById("insp-archetype").textContent = inf.unsupervised.archetype_name;
  document.getElementById("insp-sessions").textContent = inf.predicted_sessions_day.toFixed(1);

  const ci = inf.confidence_interval_90;
  document.getElementById("insp-ci").textContent =
    `90% CQR [${ci.q05_lower} – ${ci.q95_upper}] · ${inf.predicted_energy_kwh_day.toLocaleString()} kWh/d`;

  const tierBadge = document.getElementById("insp-tier-badge");
  tierBadge.textContent = inf.classification.predicted_tier.split(":")[0];
  tierBadge.className = "badge " + (
    inf.classification.predicted_class_id === 2 ? "badge-emerald" :
    (inf.classification.predicted_class_id === 1 ? "badge-amber" : "badge-rose")
  );

  const anomEl = document.getElementById("insp-anomaly-badge");
  anomEl.innerHTML = inf.unsupervised.grid_bottleneck_warning
    ? `<span style="color:#be123c;font-weight:600;">Feeder Bottleneck</span>`
    : `Headroom Adequate`;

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
    `E[f(X)] = ${shap.base_value} → f(x) = ${shap.prediction} sessions/day`;
  const topShap = shap.top_contributions.slice(0, 8);
  const trimLbl = (s) => (s.length > 22 ? s.slice(0, 21) + "…" : s);
  makeChart("mapShap", "chart-map-shap", {
    type: "bar",
    data: {
      labels: topShap.map((d) => trimLbl(d.label)),
      datasets: [{
        label: "Shapley φ",
        data: topShap.map((d) => d.shap_value),
        backgroundColor: topShap.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 3
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } }
    }
  });

  const hr = inf.hourly_24h_forecast;
  document.getElementById("insp-peak-info").textContent =
    `Peak ${hr.peak_kw} kW at ${hr.peak_hour} · Overload risk ${hr.max_overload_risk_pct}%`;
  makeChart("map24h", "chart-map-24h", {
    type: "line",
    data: {
      labels: hr.hours,
      datasets: [{
        label: "Hourly Load (kW)",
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
      plugins: { legend: { display: false } }
    }
  });
}

/* ==================== PAGE 3: SCENARIO SIMULATOR ==================== */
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

  document.getElementById("sim-out-mean").textContent = `${out.predicted_sessions_day} / day`;
  document.getElementById("sim-out-ci").textContent =
    `90% CQR [${out.confidence_interval_90.q05_lower} – ${out.confidence_interval_90.q95_upper}]`;
  document.getElementById("sim-out-tier").textContent = out.classification.predicted_tier.split(":")[0];
  document.getElementById("sim-out-probs").textContent =
    `T1 ${out.classification.probabilities["Tier-1 Prime High-ROI"]}% · T2 ${out.classification.probabilities["Tier-2 Grid-Constrained"]}%`;
  document.getElementById("sim-out-arch").textContent = out.unsupervised.archetype_name;
  document.getElementById("sim-out-grid").innerHTML = out.unsupervised.grid_bottleneck_warning
    ? `<span style="color:#be123c;font-weight:600;">Constrained feeder headroom</span>`
    : `Feeder headroom adequate`;

  const entries = Object.entries(out.all_regression_models).sort((a, b) => b[1] - a[1]);
  makeChart("simModels", "chart-sim-models", {
    type: "bar",
    data: {
      labels: entries.map((e) => e[0]),
      datasets: [{
        label: "Predicted Sessions / Day",
        data: entries.map((e) => e[1]),
        backgroundColor: entries.map((e) => e[0] === out.champion_regressor ? "#114224" : "#5e8c71"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } }
    }
  });

  const sh = out.local_shapley;
  document.getElementById("sim-shap-eq").textContent =
    `Baseline ${sh.base_value} + sum(SHAP) = ${sh.prediction} sessions/day`;
  const topS = sh.top_contributions.slice(0, 9);
  makeChart("simShap", "chart-sim-shap", {
    type: "bar",
    data: {
      labels: topS.map((d) => d.label),
      datasets: [{
        label: "Shapley φ",
        data: topS.map((d) => d.shap_value),
        backgroundColor: topS.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } }
    }
  });
}

/* ==================== PAGE 4: HOURLY LOAD PROFILE ==================== */
async function updateTemporalPage() {
  const aid = Number(document.getElementById("tmp-arch").value);
  const temp = Number(document.getElementById("tmp-temp").value);
  const chg = Number(document.getElementById("tmp-chg").value);
  const wknd = Number(document.getElementById("tmp-wknd").value);

  const res = await fetch(`/api/temporal-curve?archetype_id=${aid}&temp_c=${temp}&is_weekend=${wknd}&chargers=${chg}`);
  const curve = await res.json();

  document.getElementById("tmp-kpi-peak").textContent = `${curve.peak_kw} kW`;
  document.getElementById("tmp-kpi-hour").textContent = `At ${curve.peak_hour} (nameplate ${curve.rated_capacity_kw} kW)`;
  document.getElementById("tmp-kpi-kwh").textContent = `${curve.daily_total_kwh.toLocaleString()} kWh`;
  document.getElementById("tmp-kpi-tou").textContent = `${curve.evening_peak_window_avg_kw} kW`;
  document.getElementById("tmp-kpi-risk").textContent = `${curve.max_overload_risk_pct}%`;

  makeChart("temporalMain", "chart-temporal-main", {
    type: "line",
    data: {
      labels: curve.hours,
      datasets: [
        {
          label: "Station Power Demand (kW)",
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
          label: "Peak-Window Overload Risk (%)",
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
        y: { type: "linear", position: "left", beginAtZero: true, title: { display: true, text: "Power Demand (kW)" } },
        y1: { type: "linear", position: "right", min: 0, max: 100, grid: { drawOnChartArea: false }, title: { display: true, text: "Overload Risk (%)" } }
      }
    }
  });
}

/* ==================== PAGE 5: BATCH CSV SCORING ==================== */
async function runSampleBatchDemo() {
  const csvRes = await fetch("/api/sample-batch-csv");
  const csvText = await csvRes.text();
  const blob = new Blob([csvText], { type: "text/csv" });
  const formData = new FormData();
  formData.append("file", blob, "reference_candidates_isb_rwp.csv");
  await sendBatchFormData(formData);
}

async function uploadCustomBatchCSV() {
  const fileInput = document.getElementById("batch-csv-input");
  if (!fileInput.files.length) {
    alert("Select a CSV file first, or click 'Load 12-Site Reference Batch'.");
    return;
  }
  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  await sendBatchFormData(formData);
}

async function sendBatchFormData(formData) {
  const res = await fetch("/api/batch-predict", { method: "POST", body: formData });
  const data = await res.json();
  LAST_SCORED_CSV = data.scored_csv;

  document.getElementById("btn-download-scored").style.display = "inline-flex";
  document.getElementById("batch-kpi-row").style.display = "grid";
  document.getElementById("bkpi-rows").textContent = data.rows_scored;
  document.getElementById("bkpi-mean").textContent = `${data.avg_predicted_demand} / day`;
  document.getElementById("bkpi-t1").textContent = data.tier1_prime_count;
  document.getElementById("bkpi-alert").textContent = data.bottleneck_alerts;

  document.querySelector("#tbl-batch-results tbody").innerHTML = data.preview_records.map((r) => `
    <tr>
      <td><b>${r.name || r.site_id || 'Candidate'}</b></td>
      <td class="num"><b>${r.ml_pred_sessions_day}</b></td>
      <td class="num">[${r.ml_q05_lower} – ${r.ml_q95_upper}]</td>
      <td>${(r.ml_viability_tier || '').split(':')[0]} (${r.prob_tier1_prime_pct}%)</td>
      <td>${r.ml_cluster_archetype}</td>
      <td class="num">${r.recommended_120kw_plugs} &times; 120 kW</td>
      <td><span class="badge ${r.grid_bottleneck_alert === 'OK' ? 'badge-emerald' : 'badge-rose'}">${r.grid_bottleneck_alert === 'OK' ? 'Adequate' : 'Upgrade Feeder'}</span></td>
    </tr>
  `).join("");
}

function downloadScoredCSV() {
  if (!LAST_SCORED_CSV) return;
  const blob = new Blob([LAST_SCORED_CSV], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "scored_ev_candidates.csv";
  a.click();
}

/* ==================== PAGE 6: REGRESSION MODELS ==================== */
function renderRegressionPage() {
  const sup = OVERVIEW.supervised;
  const regList = sup.regression_leaderboard;

  makeChart("regLead", "chart-reg-leaderboard", {
    type: "bar",
    data: {
      labels: regList.map((r) => r.model),
      datasets: [
        { label: "Spatial Block 5-Fold CV R²", data: regList.map((r) => r.spatial_cv_r2), backgroundColor: "#166534", borderRadius: 3 },
        { label: "Naive Random 5-Fold CV R²", data: regList.map((r) => r.random_cv_r2), backgroundColor: "#a7c4b5", borderRadius: 3 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: { y: { min: 0.78, max: 0.96, title: { display: true, text: "R²" } } }
    }
  });

  document.querySelector("#tbl-reg-leaderboard tbody").innerHTML = regList.map((r, i) => `
    <tr class="${i === 0 ? 'champion-row' : ''}">
      <td>${r.model}${i === 0 ? ' <span class="badge badge-emerald" style="margin-left:6px;">Best</span>' : ''}</td>
      <td class="num"><b>${r.spatial_cv_r2.toFixed(4)}</b> &plusmn;${r.spatial_cv_r2_std.toFixed(3)}</td>
      <td class="num">${r.random_cv_r2.toFixed(4)}</td>
      <td class="num" style="color:${r.leakage_gap_r2 > 0.01 ? '#b45309' : '#166534'};">+${r.leakage_gap_r2.toFixed(4)}</td>
      <td class="num">${r.rmse}</td>
      <td class="num">${r.mae}</td>
      <td class="num">${r.mape_pct}%</td>
      <td class="num">${r.inference_latency_ms} ms</td>
    </tr>
  `).join("");

  const pts = sup.pred_vs_actual;
  makeChart("parity", "chart-parity", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Held-Out Spatial Zones",
          data: pts.map((p) => ({ x: p.daily_charging_sessions, y: p.oof_pred })),
          backgroundColor: "rgba(22, 101, 52, 0.48)",
          pointRadius: 3.8
        },
        {
          label: "1:1 Parity",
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
        x: { title: { display: true, text: "Observed Daily Sessions" } },
        y: { title: { display: true, text: "Spatial CV Predicted Daily Sessions" } }
      }
    }
  });

  makeChart("residuals", "chart-residuals", {
    type: "bar",
    data: {
      labels: sup.residual_histogram.bin_centers,
      datasets: [{
        label: "Zones",
        data: sup.residual_histogram.counts,
        backgroundColor: "#2d7a4d",
        borderRadius: 3
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { title: { display: true, text: "Residual (Observed − Predicted Sessions/Day)" } } }
    }
  });
}

/* ==================== PAGE 7: VIABILITY CLASSIFIER ==================== */
function renderClassificationPage() {
  const sup = OVERVIEW.supervised;
  document.querySelector("#tbl-cls-leaderboard tbody").innerHTML = sup.classification_leaderboard.map((c, i) => `
    <tr class="${i === 0 ? 'champion-row' : ''}">
      <td>${c.model}${i === 0 ? ' <span class="badge badge-emerald" style="margin-left:6px;">Best</span>' : ''}</td>
      <td class="num"><b>${c.accuracy}%</b></td>
      <td class="num">${c.macro_f1}%</td>
      <td class="num">${c.weighted_f1}%</td>
      <td class="num">${c.macro_precision}%</td>
      <td class="num">${c.macro_recall}%</td>
      <td class="num"><b>${c.roc_auc_ovr.toFixed(4)}</b></td>
    </tr>
  `).join("");

  const rocColors = ["#64748b", "#b45309", "#166534"];
  const rocDatasets = Object.entries(sup.roc_curves).map(([label, d], idx) => ({
    label: `${label.split(":")[0]} (AUC ${d.auc})`,
    data: d.fpr.map((x, k) => ({ x, y: d.tpr[k] })),
    borderColor: rocColors[idx],
    borderWidth: 2.2,
    fill: false,
    tension: 0.2,
    pointRadius: 0
  }));
  rocDatasets.push({
    label: "Baseline",
    data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
    borderColor: "#cbd8cf",
    borderDash: [4, 4],
    pointRadius: 0
  });
  makeChart("roc", "chart-roc", {
    type: "scatter",
    data: { datasets: rocDatasets },
    options: {
      showLine: true,
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "False Positive Rate" } },
        y: { min: 0, max: 1, title: { display: true, text: "True Positive Rate" } }
      }
    }
  });

  const prDatasets = Object.entries(sup.pr_curves).map(([label, d], idx) => ({
    label: label.split(":")[0],
    data: d.recall.map((x, k) => ({ x, y: d.precision[k] })),
    borderColor: rocColors[idx],
    borderWidth: 2.2,
    fill: false,
    tension: 0.2,
    pointRadius: 0
  }));
  makeChart("pr", "chart-pr", {
    type: "scatter",
    data: { datasets: prDatasets },
    options: {
      showLine: true,
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "Recall" } },
        y: { min: 0, max: 1, title: { display: true, text: "Precision" } }
      }
    }
  });

  const cm = sup.confusion_matrix;
  let cmHtml = `<div class="cm-grid"><div></div>`;
  cm.labels.forEach((l) => { cmHtml += `<div class="cm-header">Pred<br>${l}</div>`; });
  cm.matrix.forEach((row, rIdx) => {
    cmHtml += `<div class="cm-header">True<br>${cm.labels[rIdx]}</div>`;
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

  const cal = sup.calibration_curve_tier1;
  makeChart("calibration", "chart-calibration", {
    type: "scatter",
    data: {
      datasets: [
        {
          label: "Stacking Classifier",
          data: cal.mean_predicted_prob.map((x, i) => ({ x, y: cal.fraction_of_positives[i] })),
          borderColor: "#166534",
          backgroundColor: "#166534",
          showLine: true,
          pointRadius: 4
        },
        {
          label: "Ideal Calibration",
          data: [{ x: 0, y: 0 }, { x: 1, y: 1 }],
          borderColor: "#9eb0a5",
          borderDash: [4, 4],
          showLine: true,
          pointRadius: 0
        }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { min: 0, max: 1, title: { display: true, text: "Mean Predicted Tier-1 Probability" } },
        y: { min: 0, max: 1, title: { display: true, text: "Empirical Positive Fraction" } }
      }
    }
  });
}

/* ==================== PAGE 8: VALIDATION & ABLATION ==================== */
function renderDiagnosticsPage() {
  const sup = OVERVIEW.supervised;
  const unsup = OVERVIEW.unsupervised;

  const lc = sup.learning_curve;
  makeChart("lc", "chart-learning-curve", {
    type: "line",
    data: {
      labels: lc.train_sizes,
      datasets: [
        { label: "Training R²", data: lc.train_r2_mean, borderColor: "#6c8276", borderDash: [4, 3], tension: 0.25 },
        { label: "5-Fold Spatial Block CV R²", data: lc.val_r2_mean, borderColor: "#166534", backgroundColor: "rgba(22,101,52,0.1)", borderWidth: 2.4, fill: true, tension: 0.25 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Training Sample Count" } },
        y: { min: 0.80, max: 0.98, title: { display: true, text: "R²" } }
      }
    }
  });

  const vc = sup.validation_curve_max_depth;
  const hp = sup.best_hgb_hyperparams;
  document.getElementById("tuned-params-subtitle").textContent =
    `lr=${hp.learning_rate} · depth=${hp.max_depth} · leaves=${hp.max_leaf_nodes} · L2=${hp.l2_regularization}`;
  makeChart("vc", "chart-validation-curve", {
    type: "line",
    data: {
      labels: vc.param_range,
      datasets: [
        { label: "Training R²", data: vc.train_r2_mean, borderColor: "#6c8276", borderDash: [4, 3], tension: 0.25 },
        { label: "Spatial CV Validation R²", data: vc.val_r2_mean, borderColor: "#0f766e", borderWidth: 2.4, tension: 0.25 }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Max Tree Depth (max_depth)" } },
        y: { min: 0.82, max: 0.99, title: { display: true, text: "R²" } }
      }
    }
  });

  const rfecv = unsup.rfecv;
  document.getElementById("rfecv-subtitle").textContent =
    `${rfecv.optimal_n_features} optimal features · peak CV R² = ${Math.max(...rfecv.mean_cv_r2).toFixed(4)}`;
  makeChart("rfecv", "chart-rfecv", {
    type: "line",
    data: {
      labels: rfecv.n_features_tested,
      datasets: [{
        label: "5-Fold CV R²",
        data: rfecv.mean_cv_r2,
        borderColor: "#166534",
        backgroundColor: "rgba(22,101,52,0.09)",
        borderWidth: 2.2,
        fill: true,
        tension: 0.25
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Retained Features" } },
        y: { title: { display: true, text: "Cross-Validated R²" } }
      }
    }
  });

  const ab = sup.ablation_study;
  makeChart("ablation", "chart-ablation", {
    type: "bar",
    data: {
      labels: ab.map((a) => a.experiment),
      datasets: [{
        label: "Spatial Block CV R²",
        data: ab.map((a) => a.spatial_cv_r2),
        backgroundColor: ab.map((_, idx) => idx === 0 ? "#114224" : "#789c87"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { display: false } },
      scales: { x: { min: 0.78, max: 0.94, title: { display: true, text: "Spatial Block CV R²" } } }
    }
  });
}

/* ==================== PAGE 9: URBAN CLUSTERS & ANOMALIES ==================== */
function renderUnsupervisedPage() {
  const unsup = OVERVIEW.unsupervised;
  const clusterPalette = ["#0f766e", "#166534", "#475569", "#b45309"];
  const archNames = [
    "Transit & Highway Corridor",
    "Commercial & Mall Dwell Hub",
    "Institutional & Workplace Zone",
    "Suburban & Residential Catchment"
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
        x: { title: { display: true, text: `PC1 (${unsup.pca.explained_variance_pct[0]}% variance)` } },
        y: { title: { display: true, text: `PC2 (${unsup.pca.explained_variance_pct[1]}% variance)` } }
      }
    }
  });

  const sw = unsup.kmeans.sweep;
  makeChart("kmeansElbow", "chart-kmeans-elbow", {
    type: "line",
    data: {
      labels: sw.map((s) => `K=${s.k}`),
      datasets: [
        { label: "Silhouette", data: sw.map((s) => s.silhouette), borderColor: "#166534", borderWidth: 2.2, yAxisID: "y" },
        { label: "Inertia (×10³)", data: sw.map((s) => +(s.inertia / 1000).toFixed(2)), borderColor: "#6c8276", borderDash: [4, 3], yAxisID: "y1" }
      ]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        y: { position: "left", title: { display: true, text: "Silhouette" } },
        y1: { position: "right", grid: { drawOnChartArea: false }, title: { display: true, text: "Inertia (k)" } }
      }
    }
  });

  makeChart("pcaScree", "chart-pca-scree", {
    type: "bar",
    data: {
      labels: unsup.pca.explained_variance_pct.map((_, i) => `PC${i + 1}`),
      datasets: [
        { type: "line", label: "Cumulative %", data: unsup.pca.cumulative_variance_pct, borderColor: "#114224", borderWidth: 2, tension: 0.25 },
        { type: "bar", label: "Component %", data: unsup.pca.explained_variance_pct, backgroundColor: "#7ea88f", borderRadius: 3 }
      ]
    },
    options: { responsive: true, maintainAspectRatio: false }
  });

  document.querySelector("#tbl-clusters tbody").innerHTML = unsup.kmeans.cluster_profiles.map((c) => `
    <tr>
      <td><b>${c.archetype}</b></td>
      <td class="num">${c.count} (${c.share_pct}%)</td>
      <td class="num"><b>${c.avg_demand_sessions} / day</b></td>
      <td class="num">${c.avg_adt_traffic.toLocaleString()}</td>
      <td class="num">${c.avg_dwell_gravity}</td>
      <td class="num">${c.avg_headroom_kw} kW</td>
    </tr>
  `).join("");

  document.querySelector("#tbl-anomalies tbody").innerHTML = unsup.anomalies.top_bottlenecks.map((b) => `
    <tr>
      <td><code>${b.site_id}</code></td>
      <td><b>${b.name}</b></td>
      <td>${b.district_zone}</td>
      <td class="num"><span class="badge badge-emerald">${b.daily_charging_sessions} / day</span></td>
      <td class="num"><span class="badge badge-rose">${b.transformer_headroom_kw} kW</span></td>
      <td class="num">${b.feeder_11kv_dist_m} m</td>
      <td>${b.nearest_substation_name}</td>
      <td class="num">${b.anomaly_score.toFixed(3)}</td>
      <td><button class="preset-chip" onclick="jumpToSiteOnMap('${b.site_id}', ${b.lat}, ${b.lon})">Locate &rarr;</button></td>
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

/* ==================== PAGE 10: EXPLAINABILITY (XAI) ==================== */
function renderXAIPage() {
  const xai = OVERVIEW.xai_and_opt;
  const perm = xai.permutation_importance.slice(0, 14);

  makeChart("permImp", "chart-perm-imp", {
    type: "bar",
    data: {
      labels: perm.map((p) => p.label),
      datasets: [{
        label: "Permutation Importance (ΔR²)",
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
      scales: { x: { title: { display: true, text: "Mean Decrease in R² When Shuffled" } } }
    }
  });

  const sel = document.getElementById("pdp-feature-select");
  sel.innerHTML = Object.entries(xai.pdp_curves).map(([key, obj]) =>
    `<option value="${key}">${obj.label}</option>`
  ).join("");
  renderPDPChart();

  document.querySelector("#tbl-mi-ranking tbody").innerHTML = OVERVIEW.unsupervised.feature_ranking.slice(0, 14).map((f, i) => `
    <tr>
      <td class="num">${String(i + 1).padStart(2, "0")}</td>
      <td><code>${f.feature}</code></td>
      <td class="num"><b>${f.mi_regression.toFixed(4)}</b></td>
      <td class="num">${f.mi_classification.toFixed(4)}</td>
      <td class="num">${f.pearson_r.toFixed(4)}</td>
    </tr>
  `).join("");

  const flagships = OVERVIEW.spatial_zones.filter((z) => z.is_flagship === 1);
  const siteSel = document.getElementById("xai-site-select");
  siteSel.innerHTML = flagships.map((f) =>
    `<option value="${f.site_id}">${f.site_id} · ${f.name}</option>`
  ).join("");
  loadFlagshipShapleyExplorer();
}

function renderPDPChart() {
  const key = document.getElementById("pdp-feature-select").value;
  const pdp = OVERVIEW.xai_and_opt.pdp_curves[key];
  if (!pdp) return;

  makeChart("pdp", "chart-pdp", {
    type: "line",
    data: {
      labels: pdp.grid.map((g) => Number(g).toFixed(g > 100 ? 0 : 2)),
      datasets: [
        {
          label: "85th Percentile ICE",
          data: pdp.ice_p85,
          borderColor: "rgba(22,101,52,0.28)",
          borderDash: [4, 4],
          fill: false,
          pointRadius: 0
        },
        {
          label: `Mean PDP (${pdp.label})`,
          data: pdp.mean_sessions,
          borderColor: "#114224",
          borderWidth: 2.6,
          fill: false,
          tension: 0.3
        },
        {
          label: "15th Percentile ICE",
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
        x: { title: { display: true, text: pdp.label } },
        y: { title: { display: true, text: "Predicted Daily Sessions" } }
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
    `${data.site_metadata.name} · E[f(X)] = ${sh.base_value} + sum(SHAP) = ${sh.prediction} sessions/day`;

  const topC = sh.top_contributions.slice(0, 12);
  makeChart("xaiLocalShap", "chart-xai-local-shap", {
    type: "bar",
    data: {
      labels: topC.map((d) => `${d.label} (${d.value})`),
      datasets: [{
        label: "Shapley Contribution φ",
        data: topC.map((d) => d.shap_value),
        backgroundColor: topC.map((d) => d.shap_value >= 0 ? "#166534" : "#be123c"),
        borderRadius: 4
      }]
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      scales: { x: { title: { display: true, text: "Shapley Attribution φ (Δ Sessions / Day)" } } }
    }
  });
}

/* ==================== PAGE 11: GRID SITING (GUROBI) ==================== */
function initOptimizationMap() {
  OPT_MAP = L.map("opt-map", { preferCanvas: true }).setView([33.61, 73.085], 11);
  L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 18,
    attribution: "&copy; OpenStreetMap"
  }).addTo(OPT_MAP);
  OPT_MAP_LAYERS = L.layerGroup().addTo(OPT_MAP);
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
  document.getElementById("okpi-hubs").textContent = `${opt.hubs_selected} Hubs`;
  document.getElementById("okpi-plugs").textContent = `${opt.total_chargers} × 120 kW units`;
  document.getElementById("okpi-capex").textContent = `PKR ${(opt.invested_pkr / 1e6).toFixed(1)}M`;
  document.getElementById("okpi-util").textContent = `${opt.budget_utilization_pct}% of budget`;
  document.getElementById("okpi-kw").textContent = `${opt.total_reserved_grid_kw.toLocaleString()} kW`;
  document.getElementById("okpi-mode").textContent = opt.risk_mode === "robust_q95" ? "95th-percentile CQR buffer" : "Nominal mean load";
  document.getElementById("okpi-served").textContent = `${opt.daily_demand_served} / day`;
  document.getElementById("okpi-cov").textContent = `${opt.coverage_pct}% corridor coverage`;

  document.querySelector("#tbl-opt-hubs tbody").innerHTML = opt.selected_hubs.map((h) => `
    <tr>
      <td><b>${h.name}</b></td>
      <td class="num"><b>${h.installed_chargers}</b> (${h.rated_power_kw} kW)</td>
      <td class="num">${h.ml_pred_mean} / <span style="color:#b45309;">${h.ml_pred_q95}</span></td>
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
    }).bindTooltip(`<b>${f.properties.name}</b> (${f.properties.headroom_kw} kW headroom)`).addTo(OPT_MAP_LAYERS);
  });

  opt.selected_hubs.forEach((h) => {
    L.circleMarker([h.lat, h.lon], {
      radius: 10, color: "#114224", weight: 2.5, fillColor: "#166534", fillOpacity: 0.88
    }).bindTooltip(`<b>${h.name}</b><br>${h.installed_chargers} × 120 kW · PKR ${(h.capex_pkr / 1e6).toFixed(1)}M`)
      .addTo(OPT_MAP_LAYERS);
  });
}

window.addEventListener("DOMContentLoaded", initApp);
