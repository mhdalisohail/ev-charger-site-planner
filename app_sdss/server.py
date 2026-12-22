"""
FastAPI Spatial Decision Support System (SDSS) Server — GIE-419
Islamabad-Rawalpindi Urban EV Charging Infrastructure Siting

Implements all 5 formal SDSS subsystems (Densham 1991; Malczewski 1999):
  1. SDBMS  - 1,640 spatial micro-zones, 40 flagship parcels, 15 IESCO 132kV substations, 8 corridors
  2. MBMS   - ML Demand Surface + Live Gurobi MILP Multi-Constrained Siting Solver
  3. Rules  - Knowledge-Base Rule Engine (Grid headroom, voltage stability, detour, cost, equity)
  4. DGMS   - Interactive Leaflet/Chart.js Decision Dashboard (served on port 8060)
  5. Policy - Scenario Comparison (Baseline 2026 / Mid-Term 2028 / NEVP 2030) & ML-Only vs SDSS Audit

Reuses trained artifacts & datasets from ev_charging_ml_platform without modifying the CS-471 ML app.
"""

import os
import sys
import json
import numpy as np
import pandas as pd
import geopandas as gpd
from importlib import import_module
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

phase4_mod = import_module("04_xai_and_robust_optimization")
run_live_robust_gurobi = phase4_mod.run_live_robust_gurobi

DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "app_sdss", "static")

app = FastAPI(
    title="TwinCities EV SDSS — Spatial Decision Support System (GIE-419)",
    version="1.0.0",
    description="Prescriptive Gurobi MILP, MCDA Suitability, Grid Headroom & Policy Scenario SDSS"
)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
app.mount("/sdss-static", StaticFiles(directory=STATIC_DIR), name="sdss-static")

STATE = {}

# Policy economics constants (Pakistan EV fast charging context, PKR)
AVG_KWH_PER_SESSION = 38.0
TARIFF_REVENUE_PKR_KWH = 68.0
GRID_COST_PKR_KWH = 44.0
ANNUAL_OM_PER_CHARGER_PKR = 420_000.0
FIXED_CIVIL_BASE_PKR = 1_850_000.0
UNIT_CHARGER_COST_PKR = 4_500_000.0


def haversine_m(lat1, lon1, lat2_arr, lon2_arr):
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2_arr)
    dp = np.radians(lat2_arr - lat1)
    dl = np.radians(lon2_arr - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def compute_mcda_scores(df: pd.DataFrame, weights: dict):
    """Normalized Simple Additive Weighting (SAW) MCDA suitability score in [0, 100]."""
    def norm_pos(s):
        lo, hi = float(s.min()), float(s.max())
        return (s - lo) / max(hi - lo, 1e-6)

    def norm_neg(s):
        return 1.0 - norm_pos(s)

    # Demand criterion
    c_demand = norm_pos(df["pred_sessions_mean"])
    # Grid criterion (headroom + stability)
    c_grid = 0.65 * norm_pos(df["transformer_headroom_kw"]) + 0.35 * norm_pos(df["grid_voltage_stability_idx"])
    # Road / corridor accessibility criterion
    c_access = 0.55 * norm_neg(df["highway_dist_m"]) + 0.45 * norm_pos(df["betweenness_centrality"])
    # Cost efficiency criterion (lower land cost + closer feeder = higher score)
    c_cost = 0.55 * norm_neg(df["land_cost_pkr_sqft"]) + 0.45 * norm_neg(df["feeder_11kv_dist_m"])
    # Equity gap criterion (higher score for districts with lower avg demand/headroom saturation & outer areas)
    dist_avg_head = df.groupby("district_zone")["pred_sessions_mean"].transform("mean")
    c_equity = 0.55 * norm_pos(df["pop_density_sqkm"]) + 0.45 * norm_neg(dist_avg_head)

    w_d = max(0.0, float(weights.get("demand", 30)))
    w_g = max(0.0, float(weights.get("grid", 25)))
    w_a = max(0.0, float(weights.get("access", 20)))
    w_c = max(0.0, float(weights.get("cost", 15)))
    w_e = max(0.0, float(weights.get("equity", 10)))
    w_sum = max(w_d + w_g + w_a + w_c + w_e, 1e-6)

    score = 100.0 * (
        w_d * c_demand + w_g * c_grid + w_a * c_access + w_c * c_cost + w_e * c_equity
    ) / w_sum

    return {
        "score": np.round(score.values, 1),
        "c_demand": np.round(c_demand.values * 100.0, 1),
        "c_grid": np.round(c_grid.values * 100.0, 1),
        "c_access": np.round(c_access.values * 100.0, 1),
        "c_cost": np.round(c_cost.values * 100.0, 1),
        "c_equity": np.round(c_equity.values * 100.0, 1),
        "normalized_weights": {
            "demand": round(w_d / w_sum * 100.0, 1),
            "grid": round(w_g / w_sum * 100.0, 1),
            "access": round(w_a / w_sum * 100.0, 1),
            "cost": round(w_c / w_sum * 100.0, 1),
            "equity": round(w_e / w_sum * 100.0, 1),
        }
    }


def enrich_optimization_result(res: dict, df_zones: pd.DataFrame, gdf_subs: gpd.GeoDataFrame,
                               budget_pkr: float, ev_multiplier: float, risk_mode: str):
    """Attach Financial ROI, Substation Headroom Audit, District Equity, and Naive ML Comparison."""
    if res.get("status") != "optimal":
        return res

    hubs = res["selected_hubs"]
    invested = float(res["invested_pkr"])
    n_chargers = int(res["total_chargers"])
    daily_served = float(res["daily_demand_served"])

    # 1. Financial ROI & Payback
    annual_kwh = daily_served * 365.0 * AVG_KWH_PER_SESSION
    annual_gross_rev = annual_kwh * TARIFF_REVENUE_PKR_KWH
    annual_margin = annual_kwh * (TARIFF_REVENUE_PKR_KWH - GRID_COST_PKR_KWH)
    annual_om = n_chargers * ANNUAL_OM_PER_CHARGER_PKR
    annual_net = annual_margin - annual_om
    payback_yrs = round(invested / annual_net, 2) if annual_net > 0 else 99.0
    roi_5yr_pct = round(((annual_net * 5.0) - invested) / max(invested, 1.0) * 100.0, 1)

    res["financials"] = {
        "annual_kwh_mwh": round(annual_kwh / 1000.0, 1),
        "annual_revenue_m_pkr": round(annual_gross_rev / 1e6, 2),
        "annual_net_profit_m_pkr": round(annual_net / 1e6, 2),
        "payback_years": payback_yrs,
        "roi_5yr_pct": roi_5yr_pct,
        "co2_avoided_tons_yr": round(annual_kwh * 0.00072, 0),  # approx 0.72 kg CO2/kWh vs petrol
    }

    # 2. Substation-by-Substation Load Audit
    sub_reserved = {}
    sub_hub_count = {}
    sub_chg_count = {}
    for h in hubs:
        sname = h["nearest_substation"]
        sub_reserved[sname] = sub_reserved.get(sname, 0.0) + float(h["reserved_grid_kw"])
        sub_hub_count[sname] = sub_hub_count.get(sname, 0) + 1
        sub_chg_count[sname] = sub_chg_count.get(sname, 0) + int(h["installed_chargers"])

    sub_audit = []
    for _, sr in gdf_subs.iterrows():
        sname = str(sr["name"])
        headroom = float(sr["headroom_kw"])
        used = round(sub_reserved.get(sname, 0.0), 1)
        util = round(used / max(headroom, 1.0) * 100.0, 1)
        status = "CRITICAL" if util > 90 else ("WATCH" if util > 65 else "SAFE")
        sub_audit.append({
            "sub_id": str(sr["sub_id"]),
            "name": sname,
            "rated_mva": float(sr["rated_mva"]),
            "headroom_kw": round(headroom, 0),
            "reserved_kw": used,
            "remaining_kw": round(max(0.0, headroom - used), 1),
            "utilization_pct": util,
            "hubs_assigned": sub_hub_count.get(sname, 0),
            "chargers_assigned": sub_chg_count.get(sname, 0),
            "voltage_stability": float(sr["voltage_stability"]),
            "status": status
        })
    sub_audit.sort(key=lambda r: r["utilization_pct"], reverse=True)
    res["substation_audit"] = sub_audit

    # 3. District Coverage & Equity Breakdown
    hub_ids = {h["site_id"]: h for h in hubs}
    district_rows = []
    for dist_name, grp in df_zones.groupby("district_zone"):
        d_hubs = [hub_ids[sid] for sid in grp["site_id"] if sid in hub_ids]
        d_chargers = sum(h["installed_chargers"] for h in d_hubs)
        d_served = sum(h["sessions_allocated"] for h in d_hubs)
        d_demand = float(grp["pred_sessions_mean"].sum() * 0.08 * ev_multiplier)
        cov = round(min(100.0, d_served / max(d_demand, 1.0) * 100.0), 1)
        district_rows.append({
            "district": str(dist_name),
            "zones_count": int(len(grp)),
            "avg_pred_demand": round(float(grp["pred_sessions_mean"].mean()), 1),
            "hubs_placed": len(d_hubs),
            "chargers_placed": d_chargers,
            "sessions_served": round(d_served, 1),
            "est_coverage_pct": cov,
            "served_status": "SERVED" if len(d_hubs) > 0 else "GAP"
        })
    district_rows.sort(key=lambda r: r["chargers_placed"], reverse=True)
    res["district_coverage"] = district_rows
    res["districts_served"] = sum(1 for d in district_rows if d["hubs_placed"] > 0)
    res["districts_total"] = len(district_rows)

    # 4. Naive ML-Only Comparison (Greedy highest-demand sites with NO grid/equity constraints)
    df_cand = df_zones[df_zones["is_flagship"] == 1].sort_values("pred_sessions_mean", ascending=False).copy()
    spend = 0.0
    naive_subs = {}
    naive_districts = set()
    naive_hubs = 0
    naive_chargers = 0
    sub_head_map = dict(zip(gdf_subs["name"], gdf_subs["headroom_kw"]))

    for _, row in df_cand.iterrows():
        max_chg = int(np.clip(int(row["parking_bays"]) // 10, 2, 8))
        # Greedy ML always tries to install max plugs at hottest sites
        fixed = FIXED_CIVIL_BASE_PKR + float(row["feeder_11kv_dist_m"]) * 3600.0 + float(row["land_cost_pkr_sqft"]) * 310.0
        cost_max = fixed + UNIT_CHARGER_COST_PKR * max_chg
        if spend + cost_max <= budget_pkr:
            n_chg = max_chg
            cost = cost_max
        elif spend + fixed + UNIT_CHARGER_COST_PKR * 2 <= budget_pkr:
            n_chg = 2
            cost = fixed + UNIT_CHARGER_COST_PKR * 2
        else:
            continue
        spend += cost
        naive_hubs += 1
        naive_chargers += n_chg
        sname = str(row["nearest_substation_name"])
        surge = float(np.clip(row["pred_sessions_q95"] / max(row["pred_sessions_mean"], 1.0), 1.05, 1.45)) if risk_mode == "robust_q95" else 1.0
        naive_subs[sname] = naive_subs.get(sname, 0.0) + n_chg * 84.0 * surge
        naive_districts.add(str(row["district_zone"]))

    naive_overloaded = 0
    naive_max_util = 0.0
    for sname, kw in naive_subs.items():
        hr = float(sub_head_map.get(sname, 5000.0))
        u = kw / max(hr, 1.0) * 100.0
        naive_max_util = max(naive_max_util, u)
        if u > 85.0:
            naive_overloaded += 1

    sdss_max_util = max((s["utilization_pct"] for s in sub_audit), default=0.0)
    sdss_overloaded = sum(1 for s in sub_audit if s["utilization_pct"] > 100.0)

    res["ml_vs_sdss"] = {
        "naive_hubs": naive_hubs,
        "naive_chargers": naive_chargers,
        "naive_districts_served": len(naive_districts),
        "naive_charging_deserts": len(district_rows) - len(naive_districts),
        "naive_overloaded_subs": naive_overloaded,
        "naive_max_sub_util_pct": round(naive_max_util, 1),
        "sdss_hubs": res["hubs_selected"],
        "sdss_chargers": res["total_chargers"],
        "sdss_districts_served": res["districts_served"],
        "sdss_charging_deserts": res["districts_total"] - res["districts_served"],
        "sdss_overloaded_subs": sdss_overloaded,
        "sdss_max_sub_util_pct": round(sdss_max_util, 1),
    }

    return res


def load_state():
    if STATE:
        return
    print("Loading SDSS spatial database & optimization engine...")
    df_zones = pd.read_csv(os.path.join(DATA_DIR, "scored_spatial_ev_zones.csv"))
    gdf_subs = gpd.read_file(os.path.join(DATA_DIR, "iesco_substations.geojson"))

    with open(os.path.join(DATA_DIR, "iesco_substations.geojson"), "r", encoding="utf-8") as f:
        subs_geojson = json.load(f)
    with open(os.path.join(DATA_DIR, "road_corridors.geojson"), "r", encoding="utf-8") as f:
        roads_geojson = json.load(f)

    # Precompute default MCDA suitability
    default_w = {"demand": 30, "grid": 25, "access": 20, "cost": 15, "equity": 10}
    mcda_def = compute_mcda_scores(df_zones, default_w)
    df_zones["mcda_score"] = mcda_def["score"]

    STATE["df_zones"] = df_zones
    STATE["gdf_subs"] = gdf_subs
    STATE["subs_geojson"] = subs_geojson
    STATE["roads_geojson"] = roads_geojson

    # Precompute the 3 official policy presets so Scenario Comparison loads instantaneously
    presets = {}
    preset_defs = [
        ("baseline_2026", "Baseline 2026 (PKR 160M)", 160.0, 5.0, 1.0, "robust_q95"),
        ("midterm_2028", "Mid-Term 2028 (PKR 280M)", 280.0, 5.0, 1.5, "robust_q95"),
        ("nevp_2030", "NEVP 2030 Target (PKR 450M)", 450.0, 5.5, 2.2, "robust_q95"),
    ]
    for key, label, bud_m, detour, mult, mode in preset_defs:
        r = run_live_robust_gurobi(
            df_zones, gdf_subs,
            budget_pkr=bud_m * 1_000_000.0, max_detour_km=detour,
            ev_multiplier=mult, risk_mode=mode
        )
        r = enrich_optimization_result(r, df_zones, gdf_subs, bud_m * 1_000_000.0, mult, mode)
        r["label"] = label
        r["ev_multiplier"] = mult
        r["max_detour_km"] = detour
        presets[key] = r
    STATE["presets"] = presets
    print("SDSS Backend Ready on port 8060!")


@app.on_event("startup")
def on_startup():
    load_state()


class OptimizeRequest(BaseModel):
    budget_m_pkr: float = 160.0
    max_detour_km: float = 5.0
    ev_multiplier: float = 1.0
    risk_mode: str = "robust_q95"


class MCDARequest(BaseModel):
    demand: float = 30.0
    grid: float = 25.0
    access: float = 20.0
    cost: float = 15.0
    equity: float = 10.0


class SiteAssessRequest(BaseModel):
    lat: float
    lon: float
    max_detour_km: float = 5.0
    requested_chargers: int = 4


@app.get("/")
def serve_home():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/sdss/overview")
def api_overview():
    load_state()
    df = STATE["df_zones"]
    gdf_subs = STATE["gdf_subs"]

    keep_cols = [
        "site_id", "name", "is_flagship", "district_zone", "land_use_type",
        "lat", "lon", "parking_bays", "land_cost_pkr_sqft",
        "nearest_substation_id", "nearest_substation_name", "substation_dist_m",
        "feeder_11kv_dist_m", "transformer_headroom_kw", "grid_voltage_stability_idx",
        "highway_dist_m", "betweenness_centrality", "arterial_adt_traffic",
        "pred_sessions_mean", "pred_sessions_q05", "pred_sessions_q95",
        "viability_tier", "cluster_archetype", "grid_bottleneck_flag",
        "solar_canopy_potential_kw", "mcda_score"
    ]
    zones = df[keep_cols].to_dict(orient="records")

    sub_summary = []
    for _, sr in gdf_subs.iterrows():
        sname = str(sr["name"])
        s_zones = df[df["nearest_substation_name"] == sname]
        sub_summary.append({
            "sub_id": str(sr["sub_id"]),
            "name": sname,
            "lat": float(sr["lat"]),
            "lon": float(sr["lon"]),
            "voltage_kv": int(sr["voltage_kv"]),
            "rated_mva": float(sr["rated_mva"]),
            "headroom_kw": float(sr["headroom_kw"]),
            "voltage_stability": float(sr["voltage_stability"]),
            "zones_served": int(len(s_zones)),
            "flagships_near": int((s_zones["is_flagship"] == 1).sum()),
            "bottleneck_zones": int((s_zones["grid_bottleneck_flag"] == 1).sum()),
            "avg_demand": round(float(s_zones["pred_sessions_mean"].mean()), 1) if len(s_zones) else 0.0
        })

    return {
        "summary": {
            "total_zones": int(len(df)),
            "flagship_candidates": int((df["is_flagship"] == 1).sum()),
            "substations_count": int(len(gdf_subs)),
            "districts_count": int(df["district_zone"].nunique()),
            "total_headroom_mw": round(float(gdf_subs["headroom_kw"].sum()) / 1000.0, 2),
            "bottleneck_zones": int((df["grid_bottleneck_flag"] == 1).sum()),
            "avg_pred_demand": round(float(df["pred_sessions_mean"].mean()), 1),
            "tier1_sites": int(df["viability_tier"].astype(str).str.startswith("Tier-1").sum()),
        },
        "zones": zones,
        "substations_summary": sub_summary,
        "substations_geojson": STATE["subs_geojson"],
        "roads_geojson": STATE["roads_geojson"],
        "presets": STATE["presets"],
    }


@app.post("/api/sdss/optimize")
def api_optimize(req: OptimizeRequest):
    load_state()
    bud_m = float(np.clip(req.budget_m_pkr, 60.0, 800.0))
    budget_pkr = bud_m * 1_000_000.0
    detour = float(np.clip(req.max_detour_km, 2.0, 9.0))
    mult = float(np.clip(req.ev_multiplier, 0.5, 4.0))
    mode = "robust_q95" if req.risk_mode == "robust_q95" else "nominal"

    res = run_live_robust_gurobi(
        STATE["df_zones"], STATE["gdf_subs"],
        budget_pkr=budget_pkr, max_detour_km=detour,
        ev_multiplier=mult, risk_mode=mode
    )
    res = enrich_optimization_result(res, STATE["df_zones"], STATE["gdf_subs"], budget_pkr, mult, mode)
    res["ev_multiplier"] = mult
    res["max_detour_km"] = detour
    return res


@app.post("/api/sdss/mcda")
def api_mcda(req: MCDARequest):
    load_state()
    df = STATE["df_zones"].copy()
    weights = {
        "demand": req.demand,
        "grid": req.grid,
        "access": req.access,
        "cost": req.cost,
        "equity": req.equity,
    }
    mcda = compute_mcda_scores(df, weights)
    df["mcda_score"] = mcda["score"]
    df["c_demand"] = mcda["c_demand"]
    df["c_grid"] = mcda["c_grid"]
    df["c_access"] = mcda["c_access"]
    df["c_cost"] = mcda["c_cost"]
    df["c_equity"] = mcda["c_equity"]

    top_flagships = df[df["is_flagship"] == 1].sort_values("mcda_score", ascending=False).head(15)
    top_records = top_flagships[[
        "site_id", "name", "district_zone", "land_use_type", "lat", "lon",
        "mcda_score", "c_demand", "c_grid", "c_access", "c_cost", "c_equity",
        "pred_sessions_mean", "transformer_headroom_kw", "nearest_substation_name"
    ]].to_dict(orient="records")

    zone_scores = {str(r["site_id"]): float(r["mcda_score"]) for _, r in df[["site_id", "mcda_score"]].iterrows()}

    return {
        "normalized_weights": mcda["normalized_weights"],
        "top_sites": top_records,
        "zone_scores": zone_scores,
        "avg_flagship_score": round(float(df[df["is_flagship"] == 1]["mcda_score"].mean()), 1),
    }


@app.post("/api/sdss/site-assess")
def api_site_assess(req: SiteAssessRequest):
    load_state()
    df = STATE["df_zones"]
    gdf_subs = STATE["gdf_subs"]

    dists_z = haversine_m(req.lat, req.lon, df["lat"].values, df["lon"].values)
    nn_idx = np.argsort(dists_z)[:5]
    nn_w = 1.0 / np.maximum(dists_z[nn_idx], 40.0)
    nn_w /= nn_w.sum()
    nn_df = df.iloc[nn_idx]

    dists_s = haversine_m(req.lat, req.lon, gdf_subs["lat"].values, gdf_subs["lon"].values)
    s_idx = int(np.argmin(dists_s))
    sub = gdf_subs.iloc[s_idx]
    sub_dist_m = float(dists_s[s_idx])

    pred_demand = float(np.sum(nn_df["pred_sessions_mean"].values * nn_w))
    pred_q95 = float(np.sum(nn_df["pred_sessions_q95"].values * nn_w))
    tx_headroom = float(np.sum(nn_df["transformer_headroom_kw"].values * nn_w))
    feeder_dist_m = float(np.clip(sub_dist_m * 0.22 + 110.0, 75.0, 1400.0))
    highway_dist_m = float(np.sum(nn_df["highway_dist_m"].values * nn_w))
    volt_stab = float(sub["voltage_stability"])
    mcda_val = float(np.sum(nn_df["mcda_score"].values * nn_w))
    required_kw = req.requested_chargers * 84.0

    # Formal Knowledge-Base Rules
    rules = [
        {
            "rule": "Grid Transformer Headroom",
            "threshold": f">= {required_kw:.0f} kW for {req.requested_chargers}×120kW plugs",
            "observed": f"{tx_headroom:.0f} kW available",
            "passed": tx_headroom >= required_kw
        },
        {
            "rule": "11 kV Feeder Tie-In Distance",
            "threshold": "<= 1,000 m",
            "observed": f"{feeder_dist_m:.0f} m",
            "passed": feeder_dist_m <= 1000.0
        },
        {
            "rule": "Arterial Corridor Detour",
            "threshold": f"<= {req.max_detour_km:.1f} km",
            "observed": f"{highway_dist_m / 1000.0:.2f} km",
            "passed": (highway_dist_m / 1000.0) <= req.max_detour_km
        },
        {
            "rule": "IESCO Voltage Stability Index",
            "threshold": ">= 0.85",
            "observed": f"{volt_stab:.2f}",
            "passed": volt_stab >= 0.85
        }
    ]
    n_pass = sum(1 for r in rules if r["passed"])
    verdict = "SUITABLE (PASS)" if n_pass == 4 else ("CONDITIONAL (UPGRADE NEEDED)" if n_pass >= 2 else "NOT RECOMMENDED (FAIL)")

    est_capex_m = (FIXED_CIVIL_BASE_PKR + feeder_dist_m * 3600.0 + float(nn_df.iloc[0]["land_cost_pkr_sqft"]) * 310.0 + UNIT_CHARGER_COST_PKR * req.requested_chargers) / 1e6

    return {
        "lat": round(req.lat, 5),
        "lon": round(req.lon, 5),
        "district": str(nn_df.iloc[0]["district_zone"]),
        "nearest_zone": str(nn_df.iloc[0]["name"]),
        "nearest_zone_dist_m": round(float(dists_z[nn_idx[0]]), 0),
        "nearest_substation": str(sub["name"]),
        "substation_dist_km": round(sub_dist_m / 1000.0, 2),
        "pred_demand_day": round(pred_demand, 1),
        "pred_q95_day": round(pred_q95, 1),
        "mcda_score": round(mcda_val, 1),
        "required_kw": round(required_kw, 0),
        "est_capex_m_pkr": round(est_capex_m, 2),
        "verdict": verdict,
        "rules_passed": n_pass,
        "rules_total": len(rules),
        "rules": rules
    }
