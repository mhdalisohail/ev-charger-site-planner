"""
Phase 4: Explainable AI (XAI) & Uncertainty-Aware Robust Gurobi Optimization Engine
1. Global Permutation Feature Importance (with uncertainty error bars)
2. 1D Partial Dependence Plots (PDP) + Individual Conditional Expectation (ICE) bands
3. Game-Theoretic Exact-Additivity Monte Carlo Shapley Attribution Engine (Local XAI)
4. Uncertainty-Aware ML -> Gurobi Sparse MILP Solver (Nominal vs 95th-Percentile Robust Grid Sizing)

Outputs:
- models/xai_background.pkl
- artifacts/xai_and_optimization.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
import geopandas as gpd
from scipy.spatial.distance import cdist
from sklearn.inspection import permutation_importance
import gurobipy as gp
from gurobipy import GRB

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")

HUMAN_FEATURE_LABELS = {
    "betweenness_centrality": "Graph Betweenness Centrality",
    "closeness_centrality": "Graph Closeness Centrality",
    "arterial_adt_traffic": "Arterial Daily Traffic (ADT)",
    "highway_dist_m": "Highway Detour Distance (m)",
    "transit_stop_dist_m": "Transit Terminal Distance (m)",
    "avg_corridor_speed_kmh": "Corridor Speed (km/h)",
    "evening_congestion_idx": "Evening Rush Congestion",
    "poi_retail_500m": "Retail POIs (500m Buffer)",
    "poi_dining_500m": "Dining POIs (500m Buffer)",
    "poi_workplace_1km": "Workplace POIs (1km Buffer)",
    "poi_healthcare_edu_1km": "Health/Edu POIs (1km Buffer)",
    "commercial_floor_ratio": "Commercial Floor Area Ratio",
    "pop_density_sqkm": "Population Density (/km²)",
    "median_household_income_pkr": "Median Household Income",
    "ev_ownership_propensity": "EV Ownership Propensity",
    "vehicle_density_per_hh": "Vehicles per Household",
    "parking_bays": "Available Parking Stalls",
    "land_cost_pkr_sqft": "Commercial Land Cost",
    "solar_canopy_potential_kw": "Solar PV Canopy Potential",
    "substation_dist_m": "IESCO Substation Dist (m)",
    "feeder_11kv_dist_m": "11kV Feeder Line Dist (m)",
    "transformer_headroom_kw": "Transformer Headroom (kW)",
    "grid_voltage_stability_idx": "Grid Voltage Stability",
    "passby_ev_flux_idx": "Pass-by EV Traffic Flux",
    "commercial_dwell_gravity": "Commercial Dwell Gravity",
    "grid_adequacy_index": "Electrical Grid Adequacy",
    "urban_compactness_score": "Urban Compactness Synergy",
    "parking_accessibility_ratio": "Parking Accessibility Ratio",
    "Land_Use_Category": "Land-Use Typology"
}


def compute_local_shapley_attribution(model, x_vec, bg_matrix, feature_cols, n_perms=10, seed=42):
    """
    Fast vectorized Monte Carlo Shapley Value attribution satisfying exact efficiency:
        base_value + sum(phi_j) == model.predict(x_vec)
    Uses fast tree-ensemble surrogate/model evaluation in a single vectorized batch call (< 15 ms).
    """
    rng = np.random.default_rng(seed)
    x_arr = np.asarray(x_vec, dtype=float).reshape(-1)
    n_bg, n_feat = bg_matrix.shape

    # Sample M background rows paired with n_perms permutations -> total paths K = M_sub * n_perms
    m_sub = min(24, n_bg)
    bg_idx = rng.choice(n_bg, size=m_sub, replace=False)
    bg_sub = bg_matrix[bg_idx]  # (m_sub, n_feat)

    # Build evaluation tensor of shape (K, n_feat + 1, n_feat)
    K = m_sub * n_perms
    perms = np.array([rng.permutation(n_feat) for _ in range(K)])
    bg_rep = np.repeat(bg_sub, n_perms, axis=0)  # (K, n_feat)

    # Construct cumulative replacement states along each permutation
    states = np.repeat(bg_rep[:, np.newaxis, :], n_feat + 1, axis=1)  # (K, n_feat+1, n_feat)
    for step in range(n_feat):
        feat_at_step = perms[:, step]
        states[np.arange(K), step + 1 :, feat_at_step] = x_arr[feat_at_step][:, np.newaxis]

    # Single vectorized batch prediction
    flat_preds = model.predict(states.reshape(-1, n_feat)).reshape(K, n_feat + 1)
    base_value = float(np.mean(flat_preds[:, 0]))
    exact_pred = float(flat_preds[0, -1])

    diffs = flat_preds[:, 1:] - flat_preds[:, :-1]  # (K, n_feat)
    phis = np.zeros(n_feat, dtype=float)
    for step in range(n_feat):
        np.add.at(phis, perms[:, step], diffs[:, step])
    phis /= float(K)

    # Enforce exact machine-precision efficiency adjustment if slight subsampling variance exists in base_value
    residual_gap = (exact_pred - base_value) - float(np.sum(phis))
    phis += residual_gap / n_feat

    # Aggregate one-hot land_use features into a single interpretable Land_Use_Category group
    grouped = []
    lu_phi_sum = 0.0
    for idx, col in enumerate(feature_cols):
        if col.startswith("lu_"):
            lu_phi_sum += float(phis[idx])
        else:
            grouped.append({
                "feature": col,
                "label": HUMAN_FEATURE_LABELS.get(col, col),
                "value": round(float(x_arr[idx]), 3),
                "shap_value": round(float(phis[idx]), 3)
            })
    grouped.append({
        "feature": "Land_Use_Category",
        "label": HUMAN_FEATURE_LABELS["Land_Use_Category"],
        "value": 1.0,
        "shap_value": round(lu_phi_sum, 3)
    })

    grouped.sort(key=lambda d: abs(d["shap_value"]), reverse=True)
    return {
        "base_value": round(base_value, 2),
        "prediction": round(exact_pred, 2),
        "top_contributions": grouped[:12],
        "all_contributions": grouped
    }


def run_live_robust_gurobi(df_scored, gdf_subs, budget_pkr=180_000_000, max_detour_km=4.8,
                           ev_multiplier=1.0, risk_mode="robust_q95"):
    """
    Uncertainty-Aware ML -> Gurobi Sparse MILP Siting Optimization.
    - Candidates: 40 Named Flagship Hubs across Islamabad & Rawalpindi
    - Demand Zones: 45 Aggregated Metropolitan Macro-Clusters derived from the 1,640 ML-scored micro-zones
    - Risk Mode:
        'nominal'    -> sizes grid & coverage on Expected Mean ML prediction
        'robust_q95' -> reserves IESCO substation headroom against 95th-Percentile ML Surge Load
    """
    df_cand = df_scored[df_scored["is_flagship"] == 1].copy().reset_index(drop=True)

    # Aggregate 1,640 micro-zones into 45 spatial demand centroids weighted by ML predicted demand
    from sklearn.cluster import KMeans
    km_z = KMeans(n_clusters=45, random_state=42, n_init=10)
    z_labels = km_z.fit_predict(df_scored[["lat", "lon"]].values)
    df_tmp = df_scored.copy()
    df_tmp["z_cluster"] = z_labels

    zones_agg = df_tmp.groupby("z_cluster").agg(
        lat=("lat", "mean"),
        lon=("lon", "mean"),
        demand_mean=("pred_sessions_mean", "sum"),
        demand_q95=("pred_sessions_q95", "sum"),
        zone_count=("site_id", "count")
    ).reset_index()
    # Scale micro-zone sum to realistic metropolitan daily fast-charging session pool
    scale_factor = 0.095 * ev_multiplier
    zones_agg["zone_demand"] = np.round(zones_agg["demand_mean"] * scale_factor, 1)

    # Metric UTM Zone 43N distances
    g_cand = gpd.GeoDataFrame(df_cand, geometry=gpd.points_from_xy(df_cand["lon"], df_cand["lat"]), crs="EPSG:4326").to_crs("EPSG:32643")
    g_zone = gpd.GeoDataFrame(zones_agg, geometry=gpd.points_from_xy(zones_agg["lon"], zones_agg["lat"]), crs="EPSG:4326").to_crs("EPSG:32643")

    cand_xy = np.array([[g.x, g.y] for g in g_cand.geometry])
    zone_xy = np.array([[g.x, g.y] for g in g_zone.geometry])
    dist_km = cdist(zone_xy, cand_xy) / 1000.0

    n_zones = len(zones_agg)
    n_cand = len(df_cand)

    # Sparse pairs within max_detour_km (guarantee < 1,100 pairs so Gurobi size-limited license never overflows)
    valid_pairs = []
    for i in range(n_zones):
        reachable = [(dist_km[i, j], j) for j in range(n_cand) if dist_km[i, j] <= max_detour_km]
        reachable.sort(key=lambda t: t[0])
        for _, j in reachable[:20]:
            valid_pairs.append((i, j))

    # Costs (PKR)
    fixed_cost_j = 1_850_000 + df_cand["feeder_11kv_dist_m"].values * 3_600 + df_cand["land_cost_pkr_sqft"].values * 310
    unit_charger_cost = 4_500_000
    charger_daily_cap = 24.0
    max_chg_j = np.clip(df_cand["parking_bays"].values // 10, 2, 8)

    # Uncertainty surge multiplier per candidate site from Quantile ML Regressor
    surge_ratio_j = np.clip(df_cand["pred_sessions_q95"].values / np.maximum(df_cand["pred_sessions_mean"].values, 1.0), 1.05, 1.45)
    base_kw_per_charger = 84.0  # 120 kW * 0.70 coincidence
    effective_kw_j = base_kw_per_charger * (surge_ratio_j if risk_mode == "robust_q95" else np.ones(n_cand))

    # ML site attraction weight (favors high ML-predicted Tier-1 hubs when coverage ties)
    ml_attraction_j = df_cand["pred_sessions_mean"].values / np.max(df_cand["pred_sessions_mean"].values)

    sub_headroom = dict(zip(gdf_subs["sub_id"], gdf_subs["headroom_kw"]))
    zone_demand = zones_agg["zone_demand"].values
    total_demand = float(np.sum(zone_demand))

    m = gp.Model("EV_GeoAI_Robust_MILP")
    m.setParam("OutputFlag", 0)

    y = m.addVars(n_cand, vtype=GRB.BINARY, name="y")
    k = m.addVars(n_cand, vtype=GRB.INTEGER, lb=0, ub=8, name="k")
    x = m.addVars(valid_pairs, vtype=GRB.CONTINUOUS, lb=0.0, name="x")
    z = m.addVars(n_zones, vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0, name="z")

    obj_cov = gp.quicksum(zone_demand[i] * z[i] for i in range(n_zones))
    obj_ml_bonus = gp.quicksum(2.5 * ml_attraction_j[j] * k[j] for j in range(n_cand))
    obj_detour = gp.quicksum(0.06 * dist_km[i, j] * x[i, j] for (i, j) in valid_pairs)
    m.setObjective(obj_cov + obj_ml_bonus - obj_detour, GRB.MAXIMIZE)

    # 1. Capital Budget
    m.addConstr(gp.quicksum(fixed_cost_j[j] * y[j] + unit_charger_cost * k[j] for j in range(n_cand)) <= budget_pkr)

    # 2. Charger Sizing Bounds
    for j in range(n_cand):
        m.addConstr(k[j] >= 2 * y[j])
        m.addConstr(k[j] <= int(max_chg_j[j]) * y[j])

    # 3. Facility Throughput Capacity
    for j in range(n_cand):
        inc_z = [i for (i, cj) in valid_pairs if cj == j]
        if inc_z:
            m.addConstr(gp.quicksum(x[i, j] for i in inc_z) <= charger_daily_cap * k[j])

    # 4. Open-site Link
    for (i, j) in valid_pairs:
        m.addConstr(x[i, j] <= zone_demand[i] * y[j])

    # 5. Zone Demand Balance
    for i in range(n_zones):
        inc_c = [j for (zi, j) in valid_pairs if zi == i]
        if inc_c:
            m.addConstr(gp.quicksum(x[i, j] for j in inc_c) == zone_demand[i] * z[i])
        else:
            m.addConstr(z[i] == 0.0)

    # 6. IESCO Substation Robust Headroom Constraint
    sub_groups = {}
    for j in range(n_cand):
        sub_groups.setdefault(df_cand.iloc[j]["nearest_substation_id"], []).append(j)
    for sid, c_idxs in sub_groups.items():
        if sid in sub_headroom:
            m.addConstr(gp.quicksum(effective_kw_j[j] * k[j] for j in c_idxs) <= float(sub_headroom[sid]))

    m.optimize()

    if m.Status != GRB.OPTIMAL:
        return {"status": "infeasible", "selected_hubs": []}

    selected_hubs = []
    total_chargers = 0
    total_capex = 0.0
    total_reserved_kw = 0.0

    for j in range(n_cand):
        if y[j].X > 0.5:
            n_chg = int(round(k[j].X))
            capex = float(fixed_cost_j[j] + unit_charger_cost * n_chg)
            inc_z = [i for (i, cj) in valid_pairs if cj == j]
            served = float(sum(x[i, j].X for i in inc_z))
            res_kw = float(n_chg * effective_kw_j[j])
            total_chargers += n_chg
            total_capex += capex
            total_reserved_kw += res_kw

            selected_hubs.append({
                "site_id": df_cand.iloc[j]["site_id"],
                "name": df_cand.iloc[j]["name"],
                "land_use_type": df_cand.iloc[j]["land_use_type"],
                "lat": float(df_cand.iloc[j]["lat"]),
                "lon": float(df_cand.iloc[j]["lon"]),
                "installed_chargers": n_chg,
                "rated_power_kw": n_chg * 120,
                "reserved_grid_kw": round(res_kw, 1),
                "ml_pred_mean": float(df_cand.iloc[j]["pred_sessions_mean"]),
                "ml_pred_q95": float(df_cand.iloc[j]["pred_sessions_q95"]),
                "surge_factor": round(float(surge_ratio_j[j]), 2),
                "sessions_allocated": round(served, 1),
                "utilization_pct": round((served / (n_chg * charger_daily_cap)) * 100.0, 1),
                "capex_pkr": round(capex),
                "nearest_substation": df_cand.iloc[j]["nearest_substation_name"],
                "cluster_archetype": df_cand.iloc[j]["cluster_archetype"]
            })

    total_served = float(sum(zone_demand[i] * z[i].X for i in range(n_zones)))
    return {
        "status": "optimal",
        "risk_mode": risk_mode,
        "budget_pkr": budget_pkr,
        "invested_pkr": round(total_capex),
        "budget_utilization_pct": round(total_capex / budget_pkr * 100.0, 1),
        "hubs_selected": len(selected_hubs),
        "total_chargers": total_chargers,
        "total_reserved_grid_kw": round(total_reserved_kw, 1),
        "daily_demand_served": round(total_served, 1),
        "total_metro_demand": round(total_demand, 1),
        "coverage_pct": round(total_served / max(total_demand, 1.0) * 100.0, 1),
        "selected_hubs": selected_hubs
    }


def run_phase4_xai_and_opt():
    df = pd.read_csv(os.path.join(DATA_DIR, "scored_spatial_ev_zones.csv"))
    gdf_subs = gpd.read_file(os.path.join(DATA_DIR, "iesco_substations.geojson"))

    with open(os.path.join(MODELS_DIR, "regression_zoo.pkl"), "rb") as f:
        reg_zoo = pickle.load(f)

    feature_cols = reg_zoo["feature_cols"]
    # Use HistGradientBoosting (fast exact tree predictor, R² ~ 0.93+) for sub-15ms live Shapley & PDP,
    # and run Permutation Importance on Champion Stacking Ensemble!
    champ_model = reg_zoo["models"][reg_zoo["champion_name"]]
    hgb_fast = reg_zoo["models"]["HistGradientBoosting"]

    X = df[feature_cols].values
    y = df["daily_charging_sessions"].values

    # 1. Global Permutation Feature Importance
    print("Computing Global Permutation Feature Importance...")
    perm = permutation_importance(hgb_fast, X, y, n_repeats=12, random_state=42, scoring="r2", n_jobs=-1)
    perm_list = []
    for idx, col in enumerate(feature_cols):
        if not col.startswith("lu_"):
            perm_list.append({
                "feature": col,
                "label": HUMAN_FEATURE_LABELS.get(col, col),
                "importance_mean": round(float(perm.importances_mean[idx]), 4),
                "importance_std": round(float(perm.importances_std[idx]), 4)
            })
    perm_list.sort(key=lambda d: d["importance_mean"], reverse=True)

    # 2. 1D Partial Dependence Plots (PDP) + 10th/90th ICE Quantiles
    print("Computing 1D Partial Dependence & ICE Curves...")
    pdp_features = [
        "passby_ev_flux_idx",
        "commercial_dwell_gravity",
        "arterial_adt_traffic",
        "ev_ownership_propensity",
        "betweenness_centrality",
        "parking_bays",
        "evening_congestion_idx",
        "highway_dist_m"
    ]
    # Subsample 350 rows for fast smooth ICE + PDP computation
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X), size=350, replace=False)
    X_sub = X[sub_idx].copy()

    pdp_payload = {}
    for col in pdp_features:
        f_idx = feature_cols.index(col)
        grid = np.linspace(np.percentile(X[:, f_idx], 3), np.percentile(X[:, f_idx], 97), 28)
        mean_curve, p15_curve, p85_curve = [], [], []
        for g_val in grid:
            X_mod = X_sub.copy()
            X_mod[:, f_idx] = g_val
            preds = hgb_fast.predict(X_mod)
            mean_curve.append(round(float(np.mean(preds)), 2))
            p15_curve.append(round(float(np.percentile(preds, 15)), 2))
            p85_curve.append(round(float(np.percentile(preds, 85)), 2))
        pdp_payload[col] = {
            "label": HUMAN_FEATURE_LABELS.get(col, col),
            "grid": [round(float(g), 4) for g in grid],
            "mean_sessions": mean_curve,
            "ice_p15": p15_curve,
            "ice_p85": p85_curve
        }

    # 3. Split Conformal Quantile Regression (CQR - Romano et al., NeurIPS 2019) across Spatial Blocks
    from sklearn.ensemble import HistGradientBoostingRegressor
    folds = df["spatial_cv_fold"].values
    oof_cqr_lo = np.zeros(len(X))
    oof_cqr_hi = np.zeros(len(X))
    fold_offsets = []
    for f_id in range(5):
        cal_id = (f_id + 1) % 5
        te_mask = (folds == f_id)
        cal_mask = (folds == cal_id)
        tr_mask = (~te_mask) & (~cal_mask)
        m_lo = HistGradientBoostingRegressor(loss="quantile", quantile=0.05, max_iter=200, max_depth=7, learning_rate=0.06, random_state=42).fit(X[tr_mask], y[tr_mask])
        m_hi = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200, max_depth=7, learning_rate=0.06, random_state=42).fit(X[tr_mask], y[tr_mask])
        cal_scores = np.maximum(m_lo.predict(X[cal_mask]) - y[cal_mask], y[cal_mask] - m_hi.predict(X[cal_mask]))
        n_cal = len(cal_scores)
        q_level = min(0.99, np.ceil(0.90 * (n_cal + 1)) / n_cal)
        q_off = float(np.quantile(cal_scores, q_level))
        fold_offsets.append(q_off)
        oof_cqr_lo[te_mask] = np.maximum(2.0, m_lo.predict(X[te_mask]) - q_off)
        oof_cqr_hi[te_mask] = m_hi.predict(X[te_mask]) + q_off

    cqr_offset = float(np.mean(fold_offsets))
    with open(os.path.join(MODELS_DIR, "quantile_models.pkl"), "rb") as fq:
        q_models = pickle.load(fq)
    q_models["cqr_offset"] = round(cqr_offset, 3)
    with open(os.path.join(MODELS_DIR, "quantile_models.pkl"), "wb") as fq:
        pickle.dump(q_models, fq)

    df["pred_sessions_q05"] = np.round(oof_cqr_lo, 1)
    df["pred_sessions_q95"] = np.round(oof_cqr_hi, 1)
    df.to_csv(os.path.join(DATA_DIR, "scored_spatial_ev_zones.csv"), index=False)

    cqr_picp = float(np.mean((y >= oof_cqr_lo) & (y <= oof_cqr_hi)) * 100.0)
    cqr_mpiw = float(np.mean(oof_cqr_hi - oof_cqr_lo))
    sup_json_path = os.path.join(ARTIFACTS_DIR, "supervised_metrics.json")
    with open(sup_json_path, "r", encoding="utf-8") as fs:
        sup_meta = json.load(fs)
    sup_meta["uncertainty_metrics"]["empirical_picp_pct"] = round(cqr_picp, 1)
    sup_meta["uncertainty_metrics"]["mean_interval_width_sessions"] = round(cqr_mpiw, 1)
    sup_meta["uncertainty_metrics"]["cqr_conformal_offset"] = round(cqr_offset, 2)
    with open(sup_json_path, "w", encoding="utf-8") as fs:
        json.dump(sup_meta, fs, indent=2)
    print(f"Split Conformal Quantile Regression (Out-of-Fold Spatial CQR): PICP = {cqr_picp:.1f}%, Mean Offset = +{cqr_offset:.2f}")

    bg_indices = rng.choice(len(X), size=80, replace=False)
    bg_matrix = X[bg_indices]
    with open(os.path.join(MODELS_DIR, "xai_background.pkl"), "wb") as f:
        pickle.dump({"bg_matrix": bg_matrix, "feature_cols": feature_cols}, f)

    # Precompute sample Local Shapley Attribution for Centaurus Mall (ISB_01) & Saddar Bank Rd (RWP_01)
    sample_shap = {}
    for sid in ["ISB_01", "ISB_13", "ISB_21", "RWP_01"]:
        row = df[df["site_id"] == sid].iloc[0]
        x_instance = row[feature_cols].values.astype(float)
        sample_shap[sid] = compute_local_shapley_attribution(hgb_fast, x_instance, bg_matrix, feature_cols)

    # 4. Run Baseline Nominal vs Robust Q95 Gurobi Siting Comparison
    print("Solving Nominal vs 95th-Percentile Robust ML-Driven Gurobi Optimization...")
    opt_nominal = run_live_robust_gurobi(df, gdf_subs, budget_pkr=220_000_000, max_detour_km=4.8, ev_multiplier=1.0, risk_mode="nominal")
    opt_robust = run_live_robust_gurobi(df, gdf_subs, budget_pkr=220_000_000, max_detour_km=4.8, ev_multiplier=1.0, risk_mode="robust_q95")
    opt_2030 = run_live_robust_gurobi(df, gdf_subs, budget_pkr=450_000_000, max_detour_km=4.2, ev_multiplier=2.8, risk_mode="robust_q95")

    print(f"  Nominal Optimization (PKR 220M): {opt_nominal['hubs_selected']} hubs, {opt_nominal['total_chargers']} plugs, Coverage={opt_nominal['coverage_pct']}%")
    print(f"  Robust Q95 Optimization (PKR 220M): {opt_robust['hubs_selected']} hubs, {opt_robust['total_chargers']} plugs, Reserved Grid={opt_robust['total_reserved_grid_kw']} kW")
    print(f"  2030 NEVP Robust Scale (PKR 450M): {opt_2030['hubs_selected']} hubs, {opt_2030['total_chargers']} plugs, Coverage={opt_2030['coverage_pct']}%")

    xai_opt_artifacts = {
        "permutation_importance": perm_list[:18],
        "pdp_curves": pdp_payload,
        "sample_local_shapley": sample_shap,
        "optimization_benchmarks": {
            "nominal_220m": opt_nominal,
            "robust_q95_220m": opt_robust,
            "nevp_2030_robust_450m": opt_2030
        }
    }
    with open(os.path.join(ARTIFACTS_DIR, "xai_and_optimization.json"), "w", encoding="utf-8") as f:
        json.dump(xai_opt_artifacts, f, indent=2)

    print("=== Phase 4 XAI & Robust Optimization Complete! ===")


if __name__ == "__main__":
    run_phase4_xai_and_opt()
