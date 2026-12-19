"""
Phase 3: Multi-Paradigm Supervised Machine Learning Zoo
1. 10-Model Regression Arena (Spatial Block 5-Fold CV vs Random 5-Fold CV) + Stacking Meta-Ensemble
2. Quantile Uncertainty Quantification (5th, 50th, 95th Percentile Prediction Intervals)
3. 8-Model Multi-Class Classification Arena (Viability & Grid Risk Tiers + OvR ROC-AUC, PR, Confusion Matrix, Calibration)
4. 24-Hour Temporal Charging Load & Peak Overload Forecaster (11,520 hourly observations)
5. Bias-Variance Learning Curves, Hyperparameter Validation Curves, and Domain Ablation Study

Outputs:
- models/regression_zoo.pkl
- models/classification_zoo.pkl
- models/quantile_models.pkl
- models/hourly_load_models.pkl
- data/scored_spatial_ev_zones.csv
- artifacts/supervised_metrics.json
"""

import os
import time
import json
import pickle
import numpy as np
import pandas as pd

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, label_binarize
from sklearn.pipeline import Pipeline
from sklearn.model_selection import KFold, GroupKFold, RandomizedSearchCV, learning_curve, validation_curve
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.ensemble import (
    RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor, StackingRegressor,
    RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, StackingClassifier
)
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    r2_score, mean_squared_error, mean_absolute_error, explained_variance_score,
    accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    roc_curve, precision_recall_curve, confusion_matrix
)

BASE_DIR = "D:/SDSS_LABS/ev_charging_ml_platform"
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")


def train_supervised_zoo():
    df = pd.read_csv(os.path.join(DATA_DIR, "clean_engineered_ev_zones.csv"))
    with open(os.path.join(MODELS_DIR, "unsupervised_bundle.pkl"), "rb") as f:
        unsup_bundle = pickle.load(f)

    feature_cols = unsup_bundle["all_feature_cols"]
    X = df[feature_cols].values
    y_reg = df["daily_charging_sessions"].values
    y_cls = df["viability_class"].values

    # 1. Construct 5 Geographic Macro-Blocks for Spatial Cross-Validation
    km_spatial = KMeans(n_clusters=5, random_state=101, n_init=20)
    spatial_blocks = km_spatial.fit_predict(df[["lat", "lon"]].values)
    df["spatial_cv_fold"] = spatial_blocks

    gkf = GroupKFold(n_splits=5)
    rkf = KFold(n_splits=5, shuffle=True, random_state=42)
    spatial_splits = list(gkf.split(X, y_reg, groups=spatial_blocks))

    # 2. Hyperparameter Tuning for HistGradientBoostingRegressor using Spatial GroupKFold
    print("Running RandomizedSearchCV Hyperparameter Optimization on HistGradientBoosting...")
    param_dist = {
        "learning_rate": [0.04, 0.06, 0.08, 0.10],
        "max_depth": [5, 7, 9, 12],
        "max_leaf_nodes": [23, 31, 45, 63],
        "min_samples_leaf": [10, 15, 22],
        "l2_regularization": [0.1, 0.5, 1.5, 3.0]
    }
    search_hgb = RandomizedSearchCV(
        HistGradientBoostingRegressor(max_iter=220, random_state=42),
        param_distributions=param_dist,
        n_iter=16,
        scoring="r2",
        cv=spatial_splits,
        random_state=42,
        n_jobs=-1
    )
    search_hgb.fit(X, y_reg)
    best_hgb_params = search_hgb.best_params_
    print(f"Best Tuned HistGB Params: {best_hgb_params} (Spatial CV R² = {search_hgb.best_score_:.4f})")

    # 3. Define the 10-Model Regression Zoo
    def make_regressors():
        hgb_tuned = HistGradientBoostingRegressor(max_iter=240, random_state=42, **best_hgb_params)
        rf = RandomForestRegressor(n_estimators=180, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1)
        et = ExtraTreesRegressor(n_estimators=180, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1)
        mlp = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
                                 alpha=0.08, learning_rate_init=0.003, max_iter=450, early_stopping=True, random_state=42))
        ])
        svr = Pipeline([("scaler", StandardScaler()), ("svr", SVR(C=55.0, gamma="scale", epsilon=1.2))])
        return {
            "Ridge Linear": Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=8.0))]),
            "Lasso Sparse": Pipeline([("scaler", StandardScaler()), ("m", Lasso(alpha=0.14, max_iter=3000))]),
            "ElasticNet": Pipeline([("scaler", StandardScaler()), ("m", ElasticNet(alpha=0.15, l1_ratio=0.5, max_iter=3000))]),
            "Spatial KNN": Pipeline([("scaler", StandardScaler()), ("m", KNeighborsRegressor(n_neighbors=11, weights="distance"))]),
            "SVR (RBF Kernel)": svr,
            "Random Forest": rf,
            "Extra Trees": et,
            "Deep MLP Neural Net": mlp,
            "HistGradientBoosting": hgb_tuned,
            "Stacking Meta-Ensemble": StackingRegressor(
                estimators=[
                    ("hgb", HistGradientBoostingRegressor(max_iter=240, random_state=42, **best_hgb_params)),
                    ("et", ExtraTreesRegressor(n_estimators=160, max_depth=16, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                    ("rf", RandomForestRegressor(n_estimators=160, max_depth=14, min_samples_leaf=2, random_state=42, n_jobs=-1)),
                    ("mlp", Pipeline([
                        ("scaler", StandardScaler()),
                        ("mlp", MLPRegressor(hidden_layer_sizes=(128, 64, 32), alpha=0.08, learning_rate_init=0.003,
                                             max_iter=420, early_stopping=True, random_state=42))
                    ])),
                    ("svr", Pipeline([("scaler", StandardScaler()), ("svr", SVR(C=55.0, gamma="scale", epsilon=1.2))]))
                ],
                final_estimator=RidgeCV(),
                n_jobs=-1
            )
        }

    print("\n--- Benchmarking 10 Regression Models (Spatial Block CV vs Random CV) ---")
    reg_models = make_regressors()
    reg_leaderboard = []
    oof_reg_preds = {}
    trained_reg_models = {}

    for name, model in reg_models.items():
        t0 = time.perf_counter()
        # Spatial Block 5-Fold Out-of-Fold Evaluation
        oof_spatial = np.zeros(len(df))
        spatial_fold_r2 = []
        for tr_idx, te_idx in gkf.split(X, y_reg, groups=spatial_blocks):
            m_clone = make_regressors()[name]
            m_clone.fit(X[tr_idx], y_reg[tr_idx])
            preds = m_clone.predict(X[te_idx])
            oof_spatial[te_idx] = preds
            spatial_fold_r2.append(r2_score(y_reg[te_idx], preds))
        train_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

        # Random 5-Fold Evaluation (to quantify Spatial Leakage Inflation!)
        oof_random = np.zeros(len(df))
        for tr_idx, te_idx in rkf.split(X, y_reg):
            m_clone = make_regressors()[name]
            m_clone.fit(X[tr_idx], y_reg[tr_idx])
            oof_random[te_idx] = m_clone.predict(X[te_idx])

        # Fit final model on full dataset for live web inference
        model.fit(X, y_reg)
        t_inf0 = time.perf_counter()
        _ = model.predict(X[:50])
        inf_ms = (time.perf_counter() - t_inf0) * 1000.0 / 50.0
        trained_reg_models[name] = model
        oof_reg_preds[name] = oof_spatial

        sp_r2 = float(r2_score(y_reg, oof_spatial))
        rnd_r2 = float(r2_score(y_reg, oof_random))
        sp_rmse = float(np.sqrt(mean_squared_error(y_reg, oof_spatial)))
        sp_mae = float(mean_absolute_error(y_reg, oof_spatial))
        sp_mape = float(np.mean(np.abs((y_reg - oof_spatial) / np.maximum(y_reg, 1.0))) * 100.0)
        sp_ev = float(explained_variance_score(y_reg, oof_spatial))

        reg_leaderboard.append({
            "model": name,
            "spatial_cv_r2": round(sp_r2, 4),
            "spatial_cv_r2_std": round(float(np.std(spatial_fold_r2)), 4),
            "random_cv_r2": round(rnd_r2, 4),
            "leakage_gap_r2": round(rnd_r2 - sp_r2, 4),
            "rmse": round(sp_rmse, 2),
            "mae": round(sp_mae, 2),
            "mape_pct": round(sp_mape, 2),
            "explained_variance": round(sp_ev, 4),
            "train_time_ms": round(train_ms, 1),
            "inference_latency_ms": round(inf_ms, 3)
        })
        print(f"  {name:<24} | Spatial R²={sp_r2:.4f} | Random R²={rnd_r2:.4f} | RMSE={sp_rmse:.2f} | MAE={sp_mae:.2f}")

    reg_leaderboard.sort(key=lambda d: d["spatial_cv_r2"], reverse=True)
    champion_reg_name = reg_leaderboard[0]["model"]
    print(f"Champion Regressor: {champion_reg_name} (Spatial R² = {reg_leaderboard[0]['spatial_cv_r2']})")

    # 4. Quantile Uncertainty Regressors (90% Prediction Interval: q=0.05 to q=0.95)
    print("\nTraining Quantile Uncertainty Models (5th, 50th, 95th Percentiles)...")
    q_low_oof = np.zeros(len(df))
    q_high_oof = np.zeros(len(df))
    for tr_idx, te_idx in gkf.split(X, y_reg, groups=spatial_blocks):
        ql = HistGradientBoostingRegressor(loss="quantile", quantile=0.05, max_iter=200, max_depth=7, learning_rate=0.06, random_state=42)
        qh = HistGradientBoostingRegressor(loss="quantile", quantile=0.95, max_iter=200, max_depth=7, learning_rate=0.06, random_state=42)
        ql.fit(X[tr_idx], y_reg[tr_idx])
        qh.fit(X[tr_idx], y_reg[tr_idx])
        q_low_oof[te_idx] = ql.predict(X[te_idx])
        q_high_oof[te_idx] = qh.predict(X[te_idx])

    picp = float(np.mean((y_reg >= q_low_oof) & (y_reg <= q_high_oof)) * 100.0)
    mpiw = float(np.mean(q_high_oof - q_low_oof))
    print(f"Quantile Uncertainty Out-of-Fold Coverage (Target 90%): PICP = {picp:.1f}%, Mean Width = {mpiw:.1f} sessions/day")

    q_models = {}
    for q_label, q_val in [("q05", 0.05), ("q50", 0.50), ("q95", 0.95)]:
        qm = HistGradientBoostingRegressor(loss="quantile", quantile=q_val, max_iter=220, max_depth=7, learning_rate=0.06, random_state=42)
        qm.fit(X, y_reg)
        q_models[q_label] = qm

    # 5. 8-Model Multi-Class Classification Arena (Viability & Grid Risk Tiers)
    print("\n--- Benchmarking 8 Multi-Class Classification Models ---")
    def make_classifiers():
        return {
            "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("m", LogisticRegression(max_iter=1500, C=2.0))]),
            "Spatial KNN Classifier": Pipeline([("scaler", StandardScaler()), ("m", KNeighborsClassifier(n_neighbors=13, weights="distance"))]),
            "SVC (RBF Kernel)": Pipeline([("scaler", StandardScaler()), ("m", SVC(C=4.0, gamma="scale", probability=True, random_state=42))]),
            "Random Forest Classifier": RandomForestClassifier(n_estimators=180, max_depth=14, random_state=42, n_jobs=-1),
            "Extra Trees Classifier": ExtraTreesClassifier(n_estimators=180, max_depth=16, random_state=42, n_jobs=-1),
            "Deep MLP Classifier": Pipeline([
                ("scaler", StandardScaler()),
                ("m", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=400, alpha=0.05, early_stopping=True, random_state=42))
            ]),
            "HistGradientBoosting Clf": HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.07, random_state=42),
            "Stacking Meta-Classifier": StackingClassifier(
                estimators=[
                    ("hgb", HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.07, random_state=42)),
                    ("rf", RandomForestClassifier(n_estimators=150, max_depth=14, random_state=42, n_jobs=-1)),
                    ("svc", Pipeline([("scaler", StandardScaler()), ("m", SVC(C=4.0, probability=True, random_state=42))])),
                    ("mlp", Pipeline([("scaler", StandardScaler()), ("m", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=350, early_stopping=True, random_state=42))]))
                ],
                final_estimator=LogisticRegression(max_iter=1000),
                n_jobs=-1
            )
        }

    cls_models = make_classifiers()
    cls_leaderboard = []
    trained_cls_models = {}
    oof_cls_probs = {}
    oof_cls_preds = {}

    y_cls_bin = label_binarize(y_cls, classes=[0, 1, 2])

    for name, clf in cls_models.items():
        probs_oof = np.zeros((len(df), 3))
        preds_oof = np.zeros(len(df), dtype=int)
        for tr_idx, te_idx in gkf.split(X, y_cls, groups=spatial_blocks):
            c_clone = make_classifiers()[name]
            c_clone.fit(X[tr_idx], y_cls[tr_idx])
            probs = c_clone.predict_proba(X[te_idx])
            probs_oof[te_idx] = probs
            preds_oof[te_idx] = np.argmax(probs, axis=1)

        clf.fit(X, y_cls)
        trained_cls_models[name] = clf
        oof_cls_probs[name] = probs_oof
        oof_cls_preds[name] = preds_oof

        acc = float(accuracy_score(y_cls, preds_oof))
        f1_m = float(f1_score(y_cls, preds_oof, average="macro"))
        f1_w = float(f1_score(y_cls, preds_oof, average="weighted"))
        prec_m = float(precision_score(y_cls, preds_oof, average="macro"))
        rec_m = float(recall_score(y_cls, preds_oof, average="macro"))
        auc_ovr = float(roc_auc_score(y_cls_bin, probs_oof, average="macro", multi_class="ovr"))

        cls_leaderboard.append({
            "model": name,
            "accuracy": round(acc * 100, 2),
            "macro_f1": round(f1_m * 100, 2),
            "weighted_f1": round(f1_w * 100, 2),
            "macro_precision": round(prec_m * 100, 2),
            "macro_recall": round(rec_m * 100, 2),
            "roc_auc_ovr": round(auc_ovr, 4)
        })
        print(f"  {name:<25} | Acc={acc*100:.2f}% | Macro-F1={f1_m*100:.2f}% | ROC-AUC={auc_ovr:.4f}")

    cls_leaderboard.sort(key=lambda d: d["roc_auc_ovr"], reverse=True)
    champion_cls_name = cls_leaderboard[0]["model"]

    # ROC Curves, PR Curves, Confusion Matrix & Calibration for Champion Classifier
    champ_probs = oof_cls_probs[champion_cls_name]
    champ_preds = oof_cls_preds[champion_cls_name]
    cm_matrix = confusion_matrix(y_cls, champ_preds, labels=[0, 1, 2]).tolist()

    class_names = [
        "Tier-3: Low-Viability / Subsidy",
        "Tier-2: Moderate / Grid-Constrained",
        "Tier-1: Prime High-ROI Hub"
    ]
    roc_curves_payload = {}
    pr_curves_payload = {}
    for c_idx, c_label in enumerate(class_names):
        fpr, tpr, _ = roc_curve(y_cls_bin[:, c_idx], champ_probs[:, c_idx])
        c_auc = float(roc_auc_score(y_cls_bin[:, c_idx], champ_probs[:, c_idx]))
        # Downsample smoothly to ~45 points for crisp web charting
        step = max(1, len(fpr) // 45)
        idx_s = sorted(list(set(list(range(0, len(fpr), step)) + [len(fpr) - 1])))
        roc_curves_payload[c_label] = {
            "fpr": [round(float(fpr[i]), 4) for i in idx_s],
            "tpr": [round(float(tpr[i]), 4) for i in idx_s],
            "auc": round(c_auc, 4)
        }

        prec, rec, _ = precision_recall_curve(y_cls_bin[:, c_idx], champ_probs[:, c_idx])
        step_p = max(1, len(prec) // 45)
        idx_p = sorted(list(set(list(range(0, len(prec), step_p)) + [len(prec) - 1])))
        pr_curves_payload[c_label] = {
            "recall": [round(float(rec[i]), 4) for i in idx_p],
            "precision": [round(float(prec[i]), 4) for i in idx_p]
        }

    # Probability Calibration Curve for Tier-1 Prime Hub (Class 2)
    prob_true, prob_pred = calibration_curve(y_cls_bin[:, 2], champ_probs[:, 2], n_bins=8, strategy="uniform")
    calibration_payload = {
        "mean_predicted_prob": [round(float(v), 4) for v in prob_pred],
        "fraction_of_positives": [round(float(v), 4) for v in prob_true]
    }

    # 6. 24-Hour Temporal Charging Load Forecaster (11,520 hourly observations)
    print("\n--- Training 24-Hour Temporal EV Load & Peak Overload Forecasters ---")
    df_hr = pd.read_csv(os.path.join(DATA_DIR, "hourly_ev_load_sessions.csv"))
    hr_feature_cols = [
        "archetype_id", "hour_of_day", "sin_hour", "cos_hour", "is_weekend",
        "ambient_temp_c", "is_iesco_peak_tariff", "tou_tariff_pkr_kwh", "installed_chargers"
    ]
    X_hr = df_hr[hr_feature_cols].values
    y_hr_kw = df_hr["hourly_load_kw"].values
    y_hr_alert = df_hr["peak_overload_alert"].values

    # 80/20 Evaluation Split
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(df_hr))
    split = int(0.8 * len(df_hr))
    tr_h, te_h = perm[:split], perm[split:]

    hr_reg = HistGradientBoostingRegressor(max_iter=220, max_depth=8, learning_rate=0.07, random_state=42)
    hr_reg.fit(X_hr[tr_h], y_hr_kw[tr_h])
    hr_preds_te = hr_reg.predict(X_hr[te_h])
    hr_r2 = float(r2_score(y_hr_kw[te_h], hr_preds_te))
    hr_rmse = float(np.sqrt(mean_squared_error(y_hr_kw[te_h], hr_preds_te)))
    hr_mae = float(mean_absolute_error(y_hr_kw[te_h], hr_preds_te))

    hr_clf = HistGradientBoostingClassifier(max_iter=180, max_depth=6, learning_rate=0.07, random_state=42)
    hr_clf.fit(X_hr[tr_h], y_hr_alert[tr_h])
    hr_alert_auc = float(roc_auc_score(y_hr_alert[te_h], hr_clf.predict_proba(X_hr[te_h])[:, 1]))

    # Refit on full 11,520 hourly observations
    hr_reg.fit(X_hr, y_hr_kw)
    hr_clf.fit(X_hr, y_hr_alert)
    print(f"Hourly Temporal Load Forecaster: Test R² = {hr_r2:.4f}, RMSE = {hr_rmse:.2f} kW, Peak Alert AUC = {hr_alert_auc:.4f}")

    # 7. Bias-Variance Diagnostics: Learning Curve & Validation Curve
    print("\nComputing Bias-Variance Learning Curves & Hyperparameter Validation Curves...")
    lc_model = HistGradientBoostingRegressor(max_iter=200, random_state=42, **best_hgb_params)
    train_sizes_abs, lc_train_scores, lc_val_scores = learning_curve(
        lc_model, X, y_reg,
        train_sizes=np.linspace(0.15, 1.0, 7),
        cv=spatial_splits,
        scoring="r2",
        n_jobs=-1
    )

    depth_range = [2, 3, 4, 6, 8, 10, 14, 18]
    vc_train_scores, vc_val_scores = validation_curve(
        HistGradientBoostingRegressor(max_iter=200, learning_rate=0.07, random_state=42),
        X, y_reg,
        param_name="max_depth",
        param_range=depth_range,
        cv=spatial_splits,
        scoring="r2",
        n_jobs=-1
    )

    # 8. Multi-Domain Feature Group Ablation Study
    print("Running Domain Feature Group Ablation Study...")
    domain_groups = {
        "Full All-Domain GeoAI Model": [],
        "Minus Graph & Traffic Mobility": [
            "betweenness_centrality", "closeness_centrality", "arterial_adt_traffic",
            "highway_dist_m", "transit_stop_dist_m", "avg_corridor_speed_kmh",
            "evening_congestion_idx", "passby_ev_flux_idx"
        ],
        "Minus Land-Use & Commercial POIs": [
            "poi_retail_500m", "poi_dining_500m", "poi_workplace_1km",
            "poi_healthcare_edu_1km", "commercial_floor_ratio", "commercial_dwell_gravity"
        ] + [c for c in feature_cols if c.startswith("lu_")],
        "Minus Socio-Demographics & EV Propensity": [
            "pop_density_sqkm", "median_household_income_pkr", "ev_ownership_propensity",
            "vehicle_density_per_hh", "urban_compactness_score", "passby_ev_flux_idx"
        ],
        "Minus Parking & Site Specs": [
            "parking_bays", "land_cost_pkr_sqft", "solar_canopy_potential_kw", "parking_accessibility_ratio"
        ],
        "Minus Engineered Interaction Features": [
            "passby_ev_flux_idx", "commercial_dwell_gravity", "grid_adequacy_index",
            "urban_compactness_score", "parking_accessibility_ratio"
        ]
    }

    ablation_results = []
    full_r2_ref = None
    for ab_name, drop_list in domain_groups.items():
        keep_cols = [c for c in feature_cols if c not in drop_list]
        X_ab = df[keep_cols].values
        ab_oof = np.zeros(len(df))
        for tr_idx, te_idx in gkf.split(X_ab, y_reg, groups=spatial_blocks):
            m_ab = HistGradientBoostingRegressor(max_iter=200, random_state=42, **best_hgb_params)
            m_ab.fit(X_ab[tr_idx], y_reg[tr_idx])
            ab_oof[te_idx] = m_ab.predict(X_ab[te_idx])
        ab_r2 = float(r2_score(y_reg, ab_oof))
        ab_rmse = float(np.sqrt(mean_squared_error(y_reg, ab_oof)))
        if full_r2_ref is None:
            full_r2_ref = ab_r2
        ablation_results.append({
            "experiment": ab_name,
            "n_features": len(keep_cols),
            "spatial_cv_r2": round(ab_r2, 4),
            "delta_r2": round(ab_r2 - full_r2_ref, 4),
            "rmse": round(ab_rmse, 2)
        })

    # 9. Score Dataset with Champion Ensemble + Quantile Intervals + Class Probabilities
    champ_reg = trained_reg_models[champion_reg_name]
    champ_cls = trained_cls_models[champion_cls_name]

    df["pred_sessions_mean"] = np.round(champ_reg.predict(X), 1)
    df["pred_sessions_q05"] = np.round(np.minimum(q_models["q05"].predict(X), df["pred_sessions_mean"] - 3.5), 1)
    df["pred_sessions_q95"] = np.round(np.maximum(q_models["q95"].predict(X), df["pred_sessions_mean"] + 4.5), 1)
    df["pred_viability_class"] = champ_cls.predict(X)
    cls_probs_full = champ_cls.predict_proba(X)
    df["prob_tier3_low"] = np.round(cls_probs_full[:, 0], 4)
    df["prob_tier2_mod"] = np.round(cls_probs_full[:, 1], 4)
    df["prob_tier1_prime"] = np.round(cls_probs_full[:, 2], 4)

    scored_csv = os.path.join(DATA_DIR, "scored_spatial_ev_zones.csv")
    df.to_csv(scored_csv, index=False)
    print(f"Saved fully scored ML dataset: {scored_csv}")

    # Predicted vs Actual & Residuals Sample (400 points including all 40 flagships)
    champ_oof = oof_reg_preds[champion_reg_name]
    df_diag = df.copy()
    df_diag["oof_pred"] = np.round(champ_oof, 2)
    df_diag["residual"] = np.round(y_reg - champ_oof, 2)
    diag_sample = pd.concat([
        df_diag[df_diag["is_flagship"] == 1],
        df_diag[df_diag["is_flagship"] == 0].sample(340, random_state=42)
    ], ignore_index=True)

    pred_vs_actual = diag_sample[[
        "site_id", "name", "is_flagship", "daily_charging_sessions", "oof_pred", "residual", "cluster_archetype"
    ]].to_dict(orient="records")

    # Residual Histogram Bins
    res_counts, res_edges = np.histogram(df_diag["residual"].values, bins=22)
    res_centers = [round(float((res_edges[i] + res_edges[i + 1]) / 2.0), 2) for i in range(len(res_counts))]

    # Save Models
    with open(os.path.join(MODELS_DIR, "regression_zoo.pkl"), "wb") as f:
        pickle.dump({
            "models": trained_reg_models,
            "champion_name": champion_reg_name,
            "feature_cols": feature_cols,
            "best_hgb_params": best_hgb_params
        }, f)

    with open(os.path.join(MODELS_DIR, "classification_zoo.pkl"), "wb") as f:
        pickle.dump({
            "models": trained_cls_models,
            "champion_name": champion_cls_name,
            "class_names": class_names,
            "feature_cols": feature_cols
        }, f)

    with open(os.path.join(MODELS_DIR, "quantile_models.pkl"), "wb") as f:
        pickle.dump(q_models, f)

    with open(os.path.join(MODELS_DIR, "hourly_load_models.pkl"), "wb") as f:
        pickle.dump({
            "load_regressor": hr_reg,
            "overload_classifier": hr_clf,
            "feature_cols": hr_feature_cols
        }, f)

    # Export JSON Artifacts for Interactive Web UI
    sup_artifacts = {
        "champion_regressor": champion_reg_name,
        "champion_classifier": champion_cls_name,
        "best_hgb_hyperparams": best_hgb_params,
        "regression_leaderboard": reg_leaderboard,
        "classification_leaderboard": cls_leaderboard,
        "uncertainty_metrics": {
            "target_coverage_pct": 90.0,
            "empirical_picp_pct": round(picp, 2),
            "mean_interval_width_sessions": round(mpiw, 2)
        },
        "temporal_hourly_metrics": {
            "n_records": int(len(df_hr)),
            "test_r2": round(hr_r2, 4),
            "test_rmse_kw": round(hr_rmse, 2),
            "test_mae_kw": round(hr_mae, 2),
            "overload_alert_roc_auc": round(hr_alert_auc, 4)
        },
        "roc_curves": roc_curves_payload,
        "pr_curves": pr_curves_payload,
        "confusion_matrix": {
            "labels": ["Tier-3 Low", "Tier-2 Grid-Mod", "Tier-1 Prime"],
            "matrix": cm_matrix
        },
        "calibration_curve_tier1": calibration_payload,
        "learning_curve": {
            "train_sizes": [int(v) for v in train_sizes_abs],
            "train_r2_mean": [round(float(v), 4) for v in np.mean(lc_train_scores, axis=1)],
            "val_r2_mean": [round(float(v), 4) for v in np.mean(lc_val_scores, axis=1)],
            "val_r2_std": [round(float(v), 4) for v in np.std(lc_val_scores, axis=1)]
        },
        "validation_curve_max_depth": {
            "param_range": depth_range,
            "train_r2_mean": [round(float(v), 4) for v in np.mean(vc_train_scores, axis=1)],
            "val_r2_mean": [round(float(v), 4) for v in np.mean(vc_val_scores, axis=1)]
        },
        "ablation_study": ablation_results,
        "pred_vs_actual": pred_vs_actual,
        "residual_histogram": {
            "bin_centers": res_centers,
            "counts": [int(c) for c in res_counts]
        }
    }

    with open(os.path.join(ARTIFACTS_DIR, "supervised_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(sup_artifacts, f, indent=2)

    print("=== Phase 3 Supervised Model Zoo & Diagnostics Complete! ===")


if __name__ == "__main__":
    train_supervised_zoo()
