"""
FastAPI Live GeoAI & Machine Learning Backend Server
Serves the interactive EV Charging ML Platform & REST Inference APIs:
- GET  /                        -> Interactive Single-Page ML Web Application
- GET  /api/overview            -> Complete ML leaderboards, diagnostics, XAI, & 1,640 spatial zones
- GET  /api/site/{site_id}      -> Detailed site ML diagnostics, 24h load curve, & live Shapley XAI
- POST /api/predict             -> Live What-If Multi-Model Inference (All 10 models + Quantiles + XAI + 24h curve)
- POST /api/predict-coordinate  -> Click-Anywhere-on-Map Spatial Feature Extraction + Live ML Inference
- POST /api/optimize            -> Live Uncertainty-Aware ML -> Gurobi MILP Siting Solver
- POST /api/batch-predict       -> Batch CSV Auto-Scoring (Regression + Classification + Clustering + Anomalies)
- GET  /api/sample-batch-csv    -> Downloadable sample candidate CSV for live batch scoring demos
"""

import os
import io
import sys
import json
import math
import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_DIR = os.path.join(BASE_DIR, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Import Phase 4 live Shapley & Gurobi functions
from importlib import import_module
phase4_mod = import_module("04_xai_and_robust_optimization")
compute_local_shapley_attribution = phase4_mod.compute_local_shapley_attribution
run_live_robust_gurobi = phase4_mod.run_live_robust_gurobi

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
STATIC_DIR = os.path.join(BASE_DIR, "app", "static")

app = FastAPI(
    title="GeoAI & Multi-Paradigm ML Platform — Urban EV Infrastructure",
    version="2.0.0",
    description="End-to-End Supervised, Unsupervised, Temporal, Explainable AI & Robust Optimization Platform"
)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Global State Container loaded once at startup
STATE = {}


def haversine_m(lat1, lon1, lat2_arr, lon2_arr):
    r = 6371000.0
    p1 = np.radians(lat1)
    p2 = np.radians(lat2_arr)
    dp = np.radians(lat2_arr - lat1)
    dl = np.radians(lon2_arr - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arctan2(np.sqrt(a), np.sqrt(1.0 - a))


def load_platform_state():
    if STATE:
        return
    print("Loading trained ML model zoos, datasets, and spatial layers...")
    STATE["df_zones"] = pd.read_csv(os.path.join(DATA_DIR, "scored_spatial_ev_zones.csv"))
    STATE["gdf_subs"] = gpd.read_file(os.path.join(DATA_DIR, "iesco_substations.geojson"))

    with open(os.path.join(DATA_DIR, "iesco_substations.geojson"), "r", encoding="utf-8") as f:
        STATE["subs_geojson"] = json.load(f)
    with open(os.path.join(DATA_DIR, "road_corridors.geojson"), "r", encoding="utf-8") as f:
        STATE["roads_geojson"] = json.load(f)

    with open(os.path.join(MODELS_DIR, "unsupervised_bundle.pkl"), "rb") as f:
        STATE["unsup"] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "regression_zoo.pkl"), "rb") as f:
        STATE["reg_zoo"] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "classification_zoo.pkl"), "rb") as f:
        STATE["cls_zoo"] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "quantile_models.pkl"), "rb") as f:
        STATE["q_models"] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "hourly_load_models.pkl"), "rb") as f:
        STATE["hr_models"] = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "xai_background.pkl"), "rb") as f:
        STATE["xai_bg"] = pickle.load(f)

    with open(os.path.join(ARTIFACTS_DIR, "unsupervised_and_features.json"), "r", encoding="utf-8") as f:
        STATE["art_unsup"] = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "supervised_metrics.json"), "r", encoding="utf-8") as f:
        STATE["art_sup"] = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "xai_and_optimization.json"), "r", encoding="utf-8") as f:
        STATE["art_xai"] = json.load(f)
    print("All GeoAI models & artifacts loaded successfully!")


@app.on_event("startup")
def startup_event():
    load_platform_state()


class WhatIfInput(BaseModel):
    arterial_adt_traffic: float = 82000.0
    betweenness_centrality: float = 0.68
    closeness_centrality: float = 0.72
    highway_dist_m: float = 320.0
    transit_stop_dist_m: float = 420.0
    avg_corridor_speed_kmh: float = 58.0
    evening_congestion_idx: float = 0.56
    poi_retail_500m: float = 48.0
    poi_dining_500m: float = 30.0
    poi_workplace_1km: float = 52.0
    poi_healthcare_edu_1km: float = 16.0
    commercial_floor_ratio: float = 2.6
    pop_density_sqkm: float = 44000.0
    median_household_income_pkr: float = 215000.0
    ev_ownership_propensity: float = 0.64
    vehicle_density_per_hh: float = 1.45
    parking_bays: float = 75.0
    land_cost_pkr_sqft: float = 3400.0
    solar_canopy_potential_kw: float = 165.0
    substation_dist_m: float = 1450.0
    feeder_11kv_dist_m: float = 340.0
    transformer_headroom_kw: float = 1150.0
    grid_voltage_stability_idx: float = 0.92
    land_use_type: str = "Commercial_Core"
    ambient_temp_c: float = 28.0
    is_weekend: int = 0
    installed_chargers: int = 4


class CoordinateQuery(BaseModel):
    lat: float
    lon: float
    ambient_temp_c: float = 28.0
    is_weekend: int = 0
    installed_chargers: int = 4


class OptimizeQuery(BaseModel):
    budget_m_pkr: float = 220.0
    max_detour_km: float = 4.8
    ev_multiplier: float = 1.0
    risk_mode: str = "robust_q95"


def build_feature_vector(params: dict) -> tuple[np.ndarray, dict]:
    """Constructs the exact 34-dimensional engineered feature vector from raw attributes."""
    unsup = STATE["unsup"]
    feature_cols = unsup["all_feature_cols"]

    # Engineered interactions
    passby_flux = (params["arterial_adt_traffic"] / 100000.0) * params["ev_ownership_propensity"] * (0.4 + params["betweenness_centrality"])
    dwell_grav = params["poi_retail_500m"] + 1.25 * params["poi_dining_500m"] + 0.55 * params["poi_workplace_1km"]
    grid_adeq = (params["transformer_headroom_kw"] / 1000.0) * params["grid_voltage_stability_idx"] / (1.0 + params["feeder_11kv_dist_m"] / 600.0)
    urban_comp = (params["pop_density_sqkm"] / 50000.0) * params["closeness_centrality"]
    park_acc = params["parking_bays"] / (1.0 + params["highway_dist_m"] / 900.0)

    full = dict(params)
    full["passby_ev_flux_idx"] = round(float(passby_flux), 4)
    full["commercial_dwell_gravity"] = round(float(dwell_grav), 2)
    full["grid_adequacy_index"] = round(float(grid_adeq), 4)
    full["urban_compactness_score"] = round(float(urban_comp), 4)
    full["parking_accessibility_ratio"] = round(float(park_acc), 3)

    for lu in unsup["lu_types"]:
        full[f"lu_{lu}"] = 1 if params.get("land_use_type") == lu else 0

    vec = np.array([float(full[c]) for c in feature_cols], dtype=float)
    return vec, full


def forecast_24h_curve(archetype_id: int, temp_c: float, is_weekend: int, n_chargers: int) -> dict:
    hr_reg = STATE["hr_models"]["load_regressor"]
    hr_clf = STATE["hr_models"]["overload_classifier"]

    rows = []
    for h in range(24):
        temp_h = temp_c + 4.8 * math.sin((h - 9) * math.pi / 12.0)
        is_peak = 1 if (18 <= h <= 21) else 0
        tou = 68.0 if is_peak else 46.0
        rows.append([
            archetype_id, h,
            math.sin(2 * math.pi * h / 24.0),
            math.cos(2 * math.pi * h / 24.0),
            is_weekend, temp_h, is_peak, tou, n_chargers
        ])
    X_24 = np.array(rows, dtype=float)
    kw_curve = np.clip(hr_reg.predict(X_24), 2.0, n_chargers * 120.0)
    overload_probs = hr_clf.predict_proba(X_24)[:, 1]

    peak_hour = int(np.argmax(kw_curve))
    return {
        "hours": [f"{h:02d}:00" for h in range(24)],
        "load_kw": [round(float(v), 1) for v in kw_curve],
        "overload_prob_pct": [round(float(p * 100), 1) for p in overload_probs],
        "peak_kw": round(float(np.max(kw_curve)), 1),
        "peak_hour": f"{peak_hour:02d}:00",
        "daily_total_kwh": round(float(np.sum(kw_curve)), 1),
        "evening_peak_window_avg_kw": round(float(np.mean(kw_curve[18:22])), 1),
        "max_overload_risk_pct": round(float(np.max(overload_probs) * 100), 1)
    }


def run_full_single_inference(params: dict) -> dict:
    vec, full_feats = build_feature_vector(params)
    X_one = vec.reshape(1, -1)

    # 1. All 10 Regression Models Live Predictions
    reg_models = STATE["reg_zoo"]["models"]
    champ_reg_name = STATE["reg_zoo"]["champion_name"]
    all_model_preds = {}
    for m_name, model in reg_models.items():
        all_model_preds[m_name] = round(float(model.predict(X_one)[0]), 1)

    cqr_off = float(STATE["q_models"].get("cqr_offset", 4.0))
    pred_mean = all_model_preds[champ_reg_name]
    q05 = round(float(max(2.0, min(STATE["q_models"]["q05"].predict(X_one)[0] - cqr_off, pred_mean - 4.5))), 1)
    q50 = round(float(STATE["q_models"]["q50"].predict(X_one)[0]), 1)
    q95 = round(float(max(STATE["q_models"]["q95"].predict(X_one)[0] + cqr_off, pred_mean + 5.5)), 1)

    # 2. Multi-Class Viability Classification
    champ_cls_name = STATE["cls_zoo"]["champion_name"]
    champ_cls = STATE["cls_zoo"]["models"][champ_cls_name]
    cls_probs = champ_cls.predict_proba(X_one)[0]
    cls_idx = int(np.argmax(cls_probs))
    class_names = STATE["cls_zoo"]["class_names"]

    # 3. Unsupervised PCA + K-Means Cluster Archetype + IsolationForest Anomaly
    unsup = STATE["unsup"]
    X_unsup = np.array([[float(full_feats[c]) for c in unsup["unsup_cols"]]])
    X_pca = unsup["pca"].transform(unsup["std_scaler"].transform(X_unsup))
    raw_cid = int(unsup["kmeans"].predict(X_pca[:, :5])[0])
    arch_id = int(unsup["cluster_remap"][raw_cid])
    arch_name = unsup["archetype_names"][arch_id]

    iso_dict = dict(full_feats)
    iso_dict["daily_charging_sessions"] = pred_mean
    X_iso = unsup["iso_scaler"].transform(np.array([[float(iso_dict[c]) for c in unsup["iso_cols"]]]))
    is_anom = bool(unsup["iso_forest"].predict(X_iso)[0] == -1)
    anom_score = round(float(-unsup["iso_forest"].score_samples(X_iso)[0]), 4)
    grid_bottleneck = bool(pred_mean >= 105 and params["transformer_headroom_kw"] <= 680)

    # 4. 24-Hour Charging Load Forecast
    rec_chargers = int(params.get("installed_chargers") or np.clip(math.ceil(pred_mean / 24.0), 2, 8))
    curve_24h = forecast_24h_curve(
        archetype_id=arch_id,
        temp_c=float(params.get("ambient_temp_c", 28.0)),
        is_weekend=int(params.get("is_weekend", 0)),
        n_chargers=rec_chargers
    )

    # 5. Live Game-Theoretic Shapley Attribution Waterfall
    hgb_fast = reg_models["HistGradientBoosting"]
    shap_result = compute_local_shapley_attribution(
        hgb_fast, vec, STATE["xai_bg"]["bg_matrix"], STATE["xai_bg"]["feature_cols"], n_perms=8
    )

    return {
        "champion_regressor": champ_reg_name,
        "predicted_sessions_day": pred_mean,
        "predicted_energy_kwh_day": round(pred_mean * 31.5, 1),
        "confidence_interval_90": {
            "q05_lower": q05,
            "q50_median": q50,
            "q95_upper": q95
        },
        "all_regression_models": all_model_preds,
        "classification": {
            "champion_classifier": champ_cls_name,
            "predicted_class_id": cls_idx,
            "predicted_tier": class_names[cls_idx],
            "probabilities": {
                "Tier-3 Low-Viability": round(float(cls_probs[0] * 100), 1),
                "Tier-2 Grid-Constrained": round(float(cls_probs[1] * 100), 1),
                "Tier-1 Prime High-ROI": round(float(cls_probs[2] * 100), 1)
            }
        },
        "unsupervised": {
            "archetype_id": arch_id,
            "archetype_name": arch_name,
            "pc1": round(float(X_pca[0, 0]), 3),
            "pc2": round(float(X_pca[0, 1]), 3),
            "is_anomaly": is_anom,
            "anomaly_score": anom_score,
            "grid_bottleneck_warning": grid_bottleneck
        },
        "hourly_24h_forecast": curve_24h,
        "local_shapley": shap_result,
        "engineered_features": {
            "passby_ev_flux_idx": full_feats["passby_ev_flux_idx"],
            "commercial_dwell_gravity": full_feats["commercial_dwell_gravity"],
            "grid_adequacy_index": full_feats["grid_adequacy_index"],
            "urban_compactness_score": full_feats["urban_compactness_score"],
            "parking_accessibility_ratio": full_feats["parking_accessibility_ratio"]
        }
    }


@app.get("/")
def serve_index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


@app.get("/api/overview")
def api_overview():
    load_platform_state()
    df = STATE["df_zones"]

    # Send all 40 flagship sites + all 1,600 micro-zones in compact JSON schema
    zone_cols = [
        "site_id", "name", "is_flagship", "district_zone", "land_use_type",
        "lat", "lon", "arterial_adt_traffic", "parking_bays", "transformer_headroom_kw",
        "feeder_11kv_dist_m", "nearest_substation_name", "daily_charging_sessions",
        "pred_sessions_mean", "pred_sessions_q05", "pred_sessions_q95",
        "pred_viability_class", "prob_tier1_prime", "cluster_id", "cluster_archetype",
        "grid_bottleneck_flag"
    ]
    zones_payload = df[zone_cols].to_dict(orient="records")

    return {
        "project": {
            "title": "GeoAI & Multi-Paradigm Machine Learning Platform for Urban EV Charging Infrastructure",
            "region": "Islamabad–Rawalpindi Metropolitan Area",
            "total_spatial_zones": int(len(df)),
            "flagship_sites": int((df["is_flagship"] == 1).sum()),
            "hourly_temporal_records": STATE["art_sup"]["temporal_hourly_metrics"]["n_records"],
            "total_features": STATE["art_unsup"]["total_features"]
        },
        "supervised": STATE["art_sup"],
        "unsupervised": STATE["art_unsup"],
        "xai_and_opt": STATE["art_xai"],
        "substations_geojson": STATE["subs_geojson"],
        "roads_geojson": STATE["roads_geojson"],
        "spatial_zones": zones_payload
    }


@app.get("/api/temporal-curve")
def api_temporal_curve(archetype_id: int = 1, temp_c: float = 30.0, is_weekend: int = 0, chargers: int = 4):
    load_platform_state()
    aid = int(np.clip(archetype_id, 0, 3))
    n_chg = int(np.clip(chargers, 1, 12))
    curve = forecast_24h_curve(aid, float(temp_c), int(is_weekend), n_chg)
    curve["archetype_id"] = aid
    curve["archetype_name"] = STATE["unsup"]["archetype_names"][aid]
    curve["installed_chargers"] = n_chg
    curve["rated_capacity_kw"] = n_chg * 120
    return curve


@app.get("/api/site/{site_id}")
def api_site_detail(site_id: str, temp_c: float = 28.0, is_weekend: int = 0):
    load_platform_state()
    df = STATE["df_zones"]
    matches = df[df["site_id"] == site_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Site {site_id} not found")

    row = matches.iloc[0].to_dict()
    rec_chg = int(np.clip(math.ceil(row["pred_sessions_mean"] / 24.0), 2, 8))
    row["ambient_temp_c"] = temp_c
    row["is_weekend"] = is_weekend
    row["installed_chargers"] = rec_chg

    inference = run_full_single_inference(row)
    return {
        "site_metadata": {
            "site_id": row["site_id"],
            "name": row["name"],
            "is_flagship": int(row["is_flagship"]),
            "district_zone": row["district_zone"],
            "land_use_type": row["land_use_type"],
            "lat": row["lat"],
            "lon": row["lon"],
            "nearest_substation_name": row["nearest_substation_name"],
            "actual_observed_sessions": row["daily_charging_sessions"],
            "recommended_chargers": rec_chg
        },
        "raw_features": {c: row[c] for c in STATE["unsup"]["numeric_base_cols"]},
        "ml_inference": inference
    }


@app.post("/api/predict")
def api_whatif_predict(payload: WhatIfInput):
    load_platform_state()
    return run_full_single_inference(payload.model_dump())


@app.post("/api/predict-coordinate")
def api_predict_coordinate(query: CoordinateQuery):
    """
    Real-time Spatial Feature Extraction for ANY clicked (lat, lon) on the Islamabad-Rawalpindi Map
    via Inverse-Distance Weighting (IDW k=6 nearest micro-zones) + exact substation proximity!
    """
    load_platform_state()
    df = STATE["df_zones"]
    gdf_subs = STATE["gdf_subs"]

    dists_zones = haversine_m(query.lat, query.lon, df["lat"].values, df["lon"].values)
    nn_idx = np.argsort(dists_zones)[:6]
    nn_dists = np.maximum(dists_zones[nn_idx], 25.0)
    weights = (1.0 / (nn_dists ** 1.5))
    weights /= np.sum(weights)

    nn_df = df.iloc[nn_idx]
    interp_params = {}
    for col in STATE["unsup"]["numeric_base_cols"]:
        interp_params[col] = round(float(np.sum(nn_df[col].values * weights)), 3)

    # Exact substation distance override
    dists_subs = haversine_m(query.lat, query.lon, gdf_subs["lat"].values, gdf_subs["lon"].values)
    s_idx = int(np.argmin(dists_subs))
    exact_sub_dist = float(dists_subs[s_idx])
    interp_params["substation_dist_m"] = round(exact_sub_dist, 1)
    interp_params["feeder_11kv_dist_m"] = round(float(np.clip(exact_sub_dist * 0.22 + 110.0, 75.0, 1400.0)), 1)

    closest_row = nn_df.iloc[0]
    interp_params["land_use_type"] = str(closest_row["land_use_type"])
    interp_params["ambient_temp_c"] = query.ambient_temp_c
    interp_params["is_weekend"] = query.is_weekend
    interp_params["installed_chargers"] = query.installed_chargers

    inference = run_full_single_inference(interp_params)
    return {
        "clicked_location": {
            "lat": round(query.lat, 5),
            "lon": round(query.lon, 5),
            "nearest_district": str(closest_row["district_zone"]),
            "inferred_land_use": interp_params["land_use_type"],
            "nearest_substation": str(gdf_subs.iloc[s_idx]["name"]),
            "substation_dist_m": interp_params["substation_dist_m"],
            "nearest_known_zone": str(closest_row["name"]),
            "nearest_zone_dist_m": round(float(dists_zones[nn_idx[0]]), 1)
        },
        "extracted_features": interp_params,
        "ml_inference": inference
    }


@app.post("/api/optimize")
def api_run_optimization(query: OptimizeQuery):
    load_platform_state()
    budget_pkr = float(np.clip(query.budget_m_pkr, 60.0, 800.0)) * 1_000_000.0
    detour_km = float(np.clip(query.max_detour_km, 2.0, 9.0))
    mult = float(np.clip(query.ev_multiplier, 0.5, 5.0))
    mode = "robust_q95" if query.risk_mode == "robust_q95" else "nominal"
    return run_live_robust_gurobi(
        STATE["df_zones"], STATE["gdf_subs"],
        budget_pkr=budget_pkr, max_detour_km=detour_km,
        ev_multiplier=mult, risk_mode=mode
    )


@app.get("/api/sample-batch-csv")
def api_sample_batch_csv():
    load_platform_state()
    df = STATE["df_zones"]
    sample = df[df["is_flagship"] == 1].sample(12, random_state=7)[
        ["site_id", "name", "land_use_type", "lat", "lon"] + STATE["unsup"]["numeric_base_cols"]
    ]
    csv_str = sample.to_csv(index=False)
    return PlainTextResponse(content=csv_str, media_type="text/csv")


@app.post("/api/batch-predict")
async def api_batch_predict(file: UploadFile = File(...)):
    load_platform_state()
    contents = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(contents))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}")

    if len(df_in) == 0:
        raise HTTPException(status_code=400, detail="Uploaded CSV contains 0 rows.")

    unsup = STATE["unsup"]
    base_cols = unsup["numeric_base_cols"]
    medians = STATE["df_zones"][base_cols].median().to_dict()

    for c in base_cols:
        if c not in df_in.columns:
            df_in[c] = medians[c]
    df_in[base_cols] = unsup["imputer"].transform(df_in[base_cols])

    if "land_use_type" not in df_in.columns:
        df_in["land_use_type"] = "Commercial_Core"

    # Vectorized feature engineering
    df_w = df_in.copy()
    df_w["passby_ev_flux_idx"] = (df_w["arterial_adt_traffic"] / 100000.0) * df_w["ev_ownership_propensity"] * (0.4 + df_w["betweenness_centrality"])
    df_w["commercial_dwell_gravity"] = df_w["poi_retail_500m"] + 1.25 * df_w["poi_dining_500m"] + 0.55 * df_w["poi_workplace_1km"]
    df_w["grid_adequacy_index"] = (df_w["transformer_headroom_kw"] / 1000.0) * df_w["grid_voltage_stability_idx"] / (1.0 + df_w["feeder_11kv_dist_m"] / 600.0)
    df_w["urban_compactness_score"] = (df_w["pop_density_sqkm"] / 50000.0) * df_w["closeness_centrality"]
    df_w["parking_accessibility_ratio"] = df_w["parking_bays"] / (1.0 + df_w["highway_dist_m"] / 900.0)
    for lu in unsup["lu_types"]:
        df_w[f"lu_{lu}"] = (df_w["land_use_type"] == lu).astype(int)

    X_batch = df_w[unsup["all_feature_cols"]].values
    champ_reg = STATE["reg_zoo"]["models"][STATE["reg_zoo"]["champion_name"]]
    champ_cls = STATE["cls_zoo"]["models"][STATE["cls_zoo"]["champion_name"]]

    cqr_off = float(STATE["q_models"].get("cqr_offset", 4.0))
    preds_mean = np.round(champ_reg.predict(X_batch), 1)
    preds_q05 = np.round(np.maximum(2.0, np.minimum(STATE["q_models"]["q05"].predict(X_batch) - cqr_off, preds_mean - 4.5)), 1)
    preds_q95 = np.round(np.maximum(STATE["q_models"]["q95"].predict(X_batch) + cqr_off, preds_mean + 5.5), 1)
    cls_probs = champ_cls.predict_proba(X_batch)
    cls_ids = np.argmax(cls_probs, axis=1)
    class_names = STATE["cls_zoo"]["class_names"]

    X_pca = unsup["pca"].transform(unsup["std_scaler"].transform(df_w[unsup["unsup_cols"]].values))
    raw_cids = unsup["kmeans"].predict(X_pca[:, :5])
    arch_names = [unsup["archetype_names"][unsup["cluster_remap"][int(c)]] for c in raw_cids]

    df_out = df_in.copy()
    df_out["ml_pred_sessions_day"] = preds_mean
    df_out["ml_q05_lower"] = preds_q05
    df_out["ml_q95_upper"] = preds_q95
    df_out["ml_viability_tier"] = [class_names[int(i)] for i in cls_ids]
    df_out["prob_tier1_prime_pct"] = np.round(cls_probs[:, 2] * 100.0, 1)
    df_out["ml_cluster_archetype"] = arch_names
    df_out["recommended_120kw_plugs"] = np.clip(np.ceil(preds_mean / 24.0), 2, 8).astype(int)
    df_out["grid_bottleneck_alert"] = np.where((preds_mean >= 105) & (df_w["transformer_headroom_kw"] <= 680), "ALERT_UPGRADE_TX", "OK")

    preview_cols = [c for c in [
        "site_id", "name", "land_use_type", "ml_pred_sessions_day", "ml_q05_lower", "ml_q95_upper",
        "ml_viability_tier", "prob_tier1_prime_pct", "ml_cluster_archetype",
        "recommended_120kw_plugs", "grid_bottleneck_alert"
    ] if c in df_out.columns]

    return {
        "rows_scored": int(len(df_out)),
        "avg_predicted_demand": round(float(np.mean(preds_mean)), 1),
        "tier1_prime_count": int(np.sum(cls_ids == 2)),
        "bottleneck_alerts": int(np.sum(df_out["grid_bottleneck_alert"] == "ALERT_UPGRADE_TX")),
        "preview_records": df_out[preview_cols].head(50).to_dict(orient="records"),
        "scored_csv": df_out.to_csv(index=False)
    }


class MCDARequest(BaseModel):
    w_traffic: float = 35.0
    w_shops: float = 25.0
    w_grid: float = 25.0
    w_cost: float = 15.0
    min_headroom_kw: float = 500.0


@app.post("/api/mcda")
def api_mcda_rank(req: MCDARequest):
    """
    Spatial Multi-Criteria Decision Analysis (MCDA / Weighted Linear Combination)
    for interactive stakeholder weighting across the 40 major Twin-Cities hubs
    and 1,640 spatial zones.
    """
    load_platform_state()
    df = STATE["df_zones"].copy()

    def minmax(series):
        lo, hi = float(series.min()), float(series.max())
        return (series - lo) / max(hi - lo, 1e-9)

    # Criterion 1: Traffic & Road Network Centrality
    c_traffic = 0.50 * minmax(df["arterial_adt_traffic"]) + 0.30 * minmax(df["betweenness_centrality"]) + 0.20 * (1.0 - minmax(df["highway_dist_m"]))
    # Criterion 2: Commercial Shops, Dining & Parking Access
    c_shops = 0.55 * minmax(df["commercial_dwell_gravity"]) + 0.45 * minmax(df["parking_accessibility_ratio"])
    # Criterion 3: IESCO Electrical Grid Readiness
    c_grid = 0.65 * minmax(df["transformer_headroom_kw"]) + 0.35 * (1.0 - minmax(df["feeder_11kv_dist_m"]))
    # Criterion 4: Low Land & Feeder Trenching Cost
    c_cost = 0.60 * (1.0 - minmax(df["land_cost_pkr_sqft"])) + 0.40 * (1.0 - minmax(df["substation_dist_m"]))

    w_sum = max(req.w_traffic + req.w_shops + req.w_grid + req.w_cost, 1e-6)
    wt = req.w_traffic / w_sum
    ws = req.w_shops / w_sum
    wg = req.w_grid / w_sum
    wc = req.w_cost / w_sum

    df["mcda_score"] = np.round((wt * c_traffic + ws * c_shops + wg * c_grid + wc * c_cost) * 100.0, 1)
    df["c_traffic_pct"] = np.round(c_traffic * 100.0, 0)
    df["c_shops_pct"] = np.round(c_shops * 100.0, 0)
    df["c_grid_pct"] = np.round(c_grid * 100.0, 0)
    df["c_cost_pct"] = np.round(c_cost * 100.0, 0)
    df["passes_grid_screen"] = df["transformer_headroom_kw"] >= req.min_headroom_kw

    # Prioritize flagship candidate hubs that pass minimum IESCO transformer screen
    hubs = df[(df["is_flagship"] == 1) & (df["passes_grid_screen"])].sort_values("mcda_score", ascending=False)
    top_sites = []
    for rank_idx, (_, r) in enumerate(hubs.head(15).iterrows(), start=1):
        top_sites.append({
            "rank": rank_idx,
            "site_id": r["site_id"],
            "name": r["name"],
            "district_zone": r["district_zone"],
            "lat": round(float(r["lat"]), 5),
            "lon": round(float(r["lon"]), 5),
            "mcda_score": float(r["mcda_score"]),
            "ml_pred_cars": round(float(r["pred_sessions_mean"]), 0),
            "headroom_kw": round(float(r["transformer_headroom_kw"]), 0),
            "nearest_substation": r["nearest_substation_name"],
            "c_traffic": int(r["c_traffic_pct"]),
            "c_shops": int(r["c_shops_pct"]),
            "c_grid": int(r["c_grid_pct"]),
            "c_cost": int(r["c_cost_pct"]),
        })

    return {
        "normalized_weights_pct": {
            "traffic": round(wt * 100.0, 1),
            "shops": round(ws * 100.0, 1),
            "grid": round(wg * 100.0, 1),
            "cost": round(wc * 100.0, 1),
        },
        "eligible_hubs": int(len(hubs)),
        "screened_out_hubs": int(40 - len(hubs)),
        "top_sites": top_sites,
    }

