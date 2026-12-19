"""
Phase 2: Automated Preprocessing, Feature Engineering, RFECV Feature Selection,
and Unsupervised Machine Learning (PCA, K-Means, DBSCAN, IsolationForest)

Outputs:
- data/clean_engineered_ev_zones.csv
- models/unsupervised_bundle.pkl
- artifacts/unsupervised_and_features.json
"""

import os
import json
import pickle
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, DBSCAN
from sklearn.ensemble import IsolationForest, ExtraTreesRegressor
from sklearn.feature_selection import mutual_info_regression, mutual_info_classif, RFECV
from sklearn.metrics import silhouette_score, davies_bouldin_score

BASE_DIR = "D:/SDSS_LABS/ev_charging_ml_platform"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")


def run_phase2_pipeline():
    raw_path = os.path.join(DATA_DIR, "raw_spatial_ev_zones.csv")
    df = pd.read_csv(raw_path)
    print(f"Loaded raw dataset: {df.shape[0]} zones x {df.shape[1]} columns")

    # 1. Data Quality Audit & KNN Imputation
    numeric_base_cols = [
        "betweenness_centrality", "closeness_centrality", "arterial_adt_traffic",
        "highway_dist_m", "transit_stop_dist_m", "avg_corridor_speed_kmh",
        "evening_congestion_idx", "poi_retail_500m", "poi_dining_500m",
        "poi_workplace_1km", "poi_healthcare_edu_1km", "commercial_floor_ratio",
        "pop_density_sqkm", "median_household_income_pkr", "ev_ownership_propensity",
        "vehicle_density_per_hh", "parking_bays", "land_cost_pkr_sqft",
        "solar_canopy_potential_kw", "substation_dist_m", "feeder_11kv_dist_m",
        "transformer_headroom_kw", "grid_voltage_stability_idx"
    ]

    missing_audit = {col: int(df[col].isna().sum()) for col in numeric_base_cols if df[col].isna().sum() > 0}
    print(f"Missing values detected prior to KNN Imputation: {missing_audit}")

    imputer = KNNImputer(n_neighbors=7, weights="distance")
    df[numeric_base_cols] = imputer.fit_transform(df[numeric_base_cols])
    print("KNNImputer completed: 0 missing values remain.")

    # 2. Domain Non-Linear Interaction Feature Engineering
    df["passby_ev_flux_idx"] = np.round(
        (df["arterial_adt_traffic"] / 100000.0) * df["ev_ownership_propensity"] * (0.4 + df["betweenness_centrality"]),
        4
    )
    df["commercial_dwell_gravity"] = np.round(
        df["poi_retail_500m"] + 1.25 * df["poi_dining_500m"] + 0.55 * df["poi_workplace_1km"],
        2
    )
    df["grid_adequacy_index"] = np.round(
        (df["transformer_headroom_kw"] / 1000.0) * df["grid_voltage_stability_idx"] / (1.0 + df["feeder_11kv_dist_m"] / 600.0),
        4
    )
    df["urban_compactness_score"] = np.round(
        (df["pop_density_sqkm"] / 50000.0) * df["closeness_centrality"],
        4
    )
    df["parking_accessibility_ratio"] = np.round(
        df["parking_bays"] / (1.0 + df["highway_dist_m"] / 900.0),
        3
    )

    # One-hot encode land_use_type cleanly
    lu_types = [
        "Commercial_Core", "Shopping_Mall", "Transit_Interchange",
        "Highway_Fuel_Plaza", "Institutional_Tech", "Suburban_Residential"
    ]
    for lu in lu_types:
        df[f"lu_{lu}"] = (df["land_use_type"] == lu).astype(int)

    engineered_cols = [
        "passby_ev_flux_idx", "commercial_dwell_gravity", "grid_adequacy_index",
        "urban_compactness_score", "parking_accessibility_ratio"
    ]
    lu_cols = [f"lu_{lu}" for lu in lu_types]
    all_feature_cols = numeric_base_cols + engineered_cols + lu_cols

    X_raw = df[all_feature_cols].values
    y_reg = df["daily_charging_sessions"].values
    y_cls = df["viability_class"].values

    # 3. Mutual Information & RFECV Feature Selection
    print("Computing Mutual Information & RFECV Feature Selection...")
    mi_reg = mutual_info_regression(X_raw, y_reg, random_state=42)
    mi_cls = mutual_info_classif(X_raw, y_cls, random_state=42)

    feature_ranking = []
    for idx, col in enumerate(all_feature_cols):
        corr = float(np.corrcoef(df[col].values, y_reg)[0, 1])
        feature_ranking.append({
            "feature": col,
            "mi_regression": round(float(mi_reg[idx]), 4),
            "mi_classification": round(float(mi_cls[idx]), 4),
            "pearson_r": round(corr, 4)
        })
    feature_ranking.sort(key=lambda d: d["mi_regression"], reverse=True)

    # RFECV on continuous + engineered features (28 features)
    cont_feature_cols = numeric_base_cols + engineered_cols
    rfecv_estimator = ExtraTreesRegressor(n_estimators=70, max_depth=10, random_state=42, n_jobs=-1)
    rfecv = RFECV(estimator=rfecv_estimator, step=1, cv=5, scoring="r2", min_features_to_select=3, n_jobs=-1)
    rfecv.fit(df[cont_feature_cols].values, y_reg)

    rfecv_scores = rfecv.cv_results_["mean_test_score"].tolist()
    rfecv_stds = rfecv.cv_results_["std_test_score"].tolist()
    rfecv_n_features = list(range(3, 3 + len(rfecv_scores)))
    selected_rfecv_features = [c for c, sup in zip(cont_feature_cols, rfecv.support_) if sup]
    print(f"RFECV Optimal Feature Count: {rfecv.n_features_} / {len(cont_feature_cols)} (Peak CV R² = {max(rfecv_scores):.4f})")

    # 4. Unsupervised Learning: Scaling + PCA Dimensionality Reduction
    print("Running PCA Dimensionality Reduction...")
    unsup_cols = numeric_base_cols + engineered_cols
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df[unsup_cols].values)

    std_scaler = StandardScaler()
    X_std = std_scaler.fit_transform(df[unsup_cols].values)

    pca = PCA(n_components=10, random_state=42)
    X_pca = pca.fit_transform(X_std)

    df["pc1"] = np.round(X_pca[:, 0], 4)
    df["pc2"] = np.round(X_pca[:, 1], 4)
    df["pc3"] = np.round(X_pca[:, 2], 4)

    pca_variance = [round(float(v * 100), 2) for v in pca.explained_variance_ratio_]
    pca_cumulative = [round(float(v * 100), 2) for v in np.cumsum(pca.explained_variance_ratio_)]

    # Top feature loadings for PC1, PC2, PC3
    pca_loadings = []
    for i, col in enumerate(unsup_cols):
        pca_loadings.append({
            "feature": col,
            "PC1": round(float(pca.components_[0, i]), 4),
            "PC2": round(float(pca.components_[1, i]), 4),
            "PC3": round(float(pca.components_[2, i]), 4)
        })

    # 5. Unsupervised Clustering: K-Means Sweep (K=2..9) + Semantic Archetype Naming
    print("Running K-Means Elbow & Silhouette Optimization (K=2..9)...")
    X_cluster = X_pca[:, :5]  # Top 5 PCs capture structured variance cleanly without high-dim distance dilution
    kmeans_sweep = []
    for k in range(2, 10):
        km = KMeans(n_clusters=k, random_state=42, n_init=15)
        labels = km.fit_predict(X_cluster)
        sil = float(silhouette_score(X_cluster, labels))
        dbi = float(davies_bouldin_score(X_cluster, labels))
        kmeans_sweep.append({
            "k": k,
            "inertia": round(float(km.inertia_), 1),
            "silhouette": round(sil, 4),
            "davies_bouldin": round(dbi, 4)
        })

    # Fit canonical 4 Urban Charging Archetypes
    kmeans_final = KMeans(n_clusters=4, random_state=42, n_init=20)
    raw_clusters = kmeans_final.fit_predict(X_cluster)
    df["raw_cluster"] = raw_clusters

    # Assign semantic archetype names deterministically from cluster physical profiles
    cluster_stats = df.groupby("raw_cluster")[[
        "arterial_adt_traffic", "commercial_dwell_gravity", "poi_workplace_1km", "highway_dist_m", "daily_charging_sessions"
    ]].mean()

    remaining = set(range(4))
    c_commercial = int(cluster_stats.loc[list(remaining), "commercial_dwell_gravity"].idxmax())
    remaining.remove(c_commercial)
    c_transit = int(cluster_stats.loc[list(remaining), "arterial_adt_traffic"].idxmax())
    remaining.remove(c_transit)
    c_workplace = int(cluster_stats.loc[list(remaining), "poi_workplace_1km"].idxmax())
    remaining.remove(c_workplace)
    c_residential = list(remaining)[0]

    # Remap to canonical archetype IDs (0: Transit, 1: Commercial/Mall, 2: Workplace/Tech, 3: Suburban/Residential)
    remap = {
        c_transit: 0,
        c_commercial: 1,
        c_workplace: 2,
        c_residential: 3
    }
    archetype_names = {
        0: "Transit & Highway Corridor",
        1: "Commercial & Mall Dwell Hub",
        2: "Institutional & Workplace Zone",
        3: "Suburban & Residential Catchment"
    }
    df["cluster_id"] = df["raw_cluster"].map(remap)
    df["cluster_archetype"] = df["cluster_id"].map(archetype_names)
    df.drop(columns=["raw_cluster"], inplace=True)

    # 6. DBSCAN Spatial-Density Clustering (detects dense urban charging cores)
    coords_rad = np.radians(df[["lat", "lon"]].values)
    # 1.1 km haversine neighborhood (1.1 / 6371.0 radians)
    dbscan = DBSCAN(eps=1.1 / 6371.0, min_samples=14, metric="haversine")
    db_labels = dbscan.fit_predict(coords_rad)
    df["dbscan_core_id"] = db_labels
    n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
    n_db_noise = int(np.sum(db_labels == -1))
    print(f"DBSCAN discovered {n_db_clusters} dense spatial urban cores ({n_db_noise} peripheral outlier nodes).")

    # 7. Unsupervised Anomaly Detection: IsolationForest for Grid-Demand Bottlenecks
    iso_cols = [
        "daily_charging_sessions", "arterial_adt_traffic", "commercial_dwell_gravity",
        "transformer_headroom_kw", "feeder_11kv_dist_m", "grid_voltage_stability_idx"
    ]
    iso_scaler = StandardScaler()
    X_iso = iso_scaler.fit_transform(df[iso_cols].values)
    iso_forest = IsolationForest(n_estimators=200, contamination=0.05, random_state=42)
    iso_preds = iso_forest.fit_predict(X_iso)
    iso_scores = -iso_forest.score_samples(X_iso)  # Higher = more anomalous

    df["anomaly_score"] = np.round(iso_scores, 4)
    df["is_anomaly"] = (iso_preds == -1).astype(int)

    # Specifically tag Severe Grid-Bottleneck Hotspots (High EV demand > 110 sessions/day but low transformer headroom < 680 kW)
    df["grid_bottleneck_flag"] = (
        ((df["daily_charging_sessions"] >= 105) & (df["transformer_headroom_kw"] <= 680))
        | ((df["is_anomaly"] == 1) & (df["daily_charging_sessions"] >= 120) & (df["transformer_headroom_kw"] <= 820))
    ).astype(int)

    clean_csv = os.path.join(DATA_DIR, "clean_engineered_ev_zones.csv")
    df.to_csv(clean_csv, index=False)
    print(f"Saved clean engineered dataset: {clean_csv} ({df.shape[0]} rows, {df.shape[1]} cols)")

    # Cluster Profile Summary for Web UI
    cluster_profiles = []
    for cid in range(4):
        sub = df[df["cluster_id"] == cid]
        cluster_profiles.append({
            "cluster_id": cid,
            "archetype": archetype_names[cid],
            "count": int(len(sub)),
            "share_pct": round(len(sub) / len(df) * 100, 1),
            "avg_demand_sessions": round(float(sub["daily_charging_sessions"].mean()), 1),
            "avg_adt_traffic": int(round(sub["arterial_adt_traffic"].mean())),
            "avg_dwell_gravity": round(float(sub["commercial_dwell_gravity"].mean()), 1),
            "avg_headroom_kw": int(round(sub["transformer_headroom_kw"].mean())),
            "avg_parking_bays": int(round(sub["parking_bays"].mean()))
        })

    # Top 15 Grid Bottleneck Anomalies
    bottlenecks_df = df[df["grid_bottleneck_flag"] == 1].sort_values(
        by=["daily_charging_sessions", "anomaly_score"], ascending=False
    ).head(18)
    bottleneck_records = bottlenecks_df[[
        "site_id", "name", "district_zone", "lat", "lon", "daily_charging_sessions",
        "transformer_headroom_kw", "feeder_11kv_dist_m", "nearest_substation_name", "anomaly_score"
    ]].to_dict(orient="records")

    # Correlation Matrix on Top 12 Interpretable Variables
    corr_cols = [
        "daily_charging_sessions", "passby_ev_flux_idx", "commercial_dwell_gravity",
        "arterial_adt_traffic", "betweenness_centrality", "closeness_centrality",
        "ev_ownership_propensity", "parking_bays", "pop_density_sqkm",
        "evening_congestion_idx", "transformer_headroom_kw", "highway_dist_m"
    ]
    corr_mat = df[corr_cols].corr().round(3).values.tolist()

    # Sample 450 points (including all 40 flagships) for fast interactive 2D PCA chart
    pca_sample_df = pd.concat([
        df[df["is_flagship"] == 1],
        df[df["is_flagship"] == 0].sample(410, random_state=42)
    ], ignore_index=True)
    pca_scatter = pca_sample_df[[
        "site_id", "name", "is_flagship", "pc1", "pc2", "cluster_id",
        "cluster_archetype", "daily_charging_sessions", "is_anomaly"
    ]].to_dict(orient="records")

    # Serialize Unsupervised Models Bundle
    unsup_bundle = {
        "imputer": imputer,
        "robust_scaler": scaler,
        "std_scaler": std_scaler,
        "pca": pca,
        "kmeans": kmeans_final,
        "cluster_remap": remap,
        "archetype_names": archetype_names,
        "iso_scaler": iso_scaler,
        "iso_forest": iso_forest,
        "iso_cols": iso_cols,
        "numeric_base_cols": numeric_base_cols,
        "engineered_cols": engineered_cols,
        "unsup_cols": unsup_cols,
        "lu_types": lu_types,
        "all_feature_cols": all_feature_cols
    }
    with open(os.path.join(MODELS_DIR, "unsupervised_bundle.pkl"), "wb") as f:
        pickle.dump(unsup_bundle, f)

    artifacts_payload = {
        "missing_audit_imputed": missing_audit,
        "total_zones": int(len(df)),
        "total_features": len(all_feature_cols),
        "rfecv": {
            "n_features_tested": rfecv_n_features,
            "mean_cv_r2": [round(s, 4) for s in rfecv_scores],
            "std_cv_r2": [round(s, 4) for s in rfecv_stds],
            "optimal_n_features": int(rfecv.n_features_),
            "selected_features": selected_rfecv_features
        },
        "feature_ranking": feature_ranking[:20],
        "pca": {
            "explained_variance_pct": pca_variance,
            "cumulative_variance_pct": pca_cumulative,
            "top_loadings": pca_loadings[:15],
            "scatter_points": pca_scatter
        },
        "kmeans": {
            "sweep": kmeans_sweep,
            "cluster_profiles": cluster_profiles
        },
        "dbscan": {
            "n_dense_cores": int(n_db_clusters),
            "n_peripheral_outliers": n_db_noise
        },
        "anomalies": {
            "total_anomalies": int(df["is_anomaly"].sum()),
            "total_grid_bottlenecks": int(df["grid_bottleneck_flag"].sum()),
            "top_bottlenecks": bottleneck_records
        },
        "correlation": {
            "labels": corr_cols,
            "matrix": corr_mat
        }
    }
    with open(os.path.join(ARTIFACTS_DIR, "unsupervised_and_features.json"), "w", encoding="utf-8") as f:
        json.dump(artifacts_payload, f, indent=2)

    print("=== Phase 2 Preprocessing, RFECV & Unsupervised ML Complete! ===")


if __name__ == "__main__":
    run_phase2_pipeline()
