"""
Phase 5: Publication-Grade ML Figures & Executed Master Jupyter Notebook Generator
Generates:
- reports/figures/fig1_regression_and_leakage_benchmark.png
- reports/figures/fig2_classification_roc_and_confusion.png
- reports/figures/fig3_unsupervised_pca_and_kmeans.png
- reports/figures/fig4_xai_permutation_and_shapley.png
- notebooks/EV_Charging_Complete_ML_Pipeline.ipynb (with real pre-populated execution outputs!)
"""

import os
import io
import json
import contextlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = "D:/SDSS_LABS/ev_charging_ml_platform"
DATA_DIR = os.path.join(BASE_DIR, "data")
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
NB_PATH = os.path.join(BASE_DIR, "notebooks", "EV_Charging_Complete_ML_Pipeline.ipynb")


def generate_publication_figures():
    with open(os.path.join(ARTIFACTS_DIR, "supervised_metrics.json"), "r", encoding="utf-8") as f:
        sup = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "unsupervised_and_features.json"), "r", encoding="utf-8") as f:
        unsup = json.load(f)
    with open(os.path.join(ARTIFACTS_DIR, "xai_and_optimization.json"), "r", encoding="utf-8") as f:
        xai = json.load(f)

    plt.rcParams["font.sans-serif"] = "Segoe UI"
    plt.rcParams["axes.edgecolor"] = "#cbd5e1"

    # Figure 1: 10-Model Regression Benchmark + Out-of-Fold Parity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=200)
    reg = sup["regression_leaderboard"][::-1]
    y_pos = np.arange(len(reg))
    ax1.barh(y_pos + 0.18, [r["spatial_cv_r2"] for r in reg], height=0.35, color="#059669", label="Spatial Block 5-Fold CV R²")
    ax1.barh(y_pos - 0.18, [r["random_cv_r2"] for r in reg], height=0.35, color="#93c5fd", label="Random 5-Fold CV R²")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([r["model"] for r in reg], fontsize=9)
    ax1.set_xlim(0.80, 0.95)
    ax1.set_xlabel("Coefficient of Determination (R²)")
    ax1.set_title("A. 10-Model Regression Arena (Spatial vs Random CV)", fontweight="bold", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(axis="x", alpha=0.25)

    pts = sup["pred_vs_actual"]
    obs = [p["daily_charging_sessions"] for p in pts]
    prd = [p["oof_pred"] for p in pts]
    ax2.scatter(obs, prd, alpha=0.55, s=22, color="#4f46e5", edgecolors="none", label="Out-of-Fold Spatial Zones")
    ax2.plot([10, 250], [10, 250], "--", color="#059669", lw=2, label="Ideal Parity (y = x)")
    ax2.set_xlabel("Observed Daily Charging Sessions")
    ax2.set_ylabel("Spatial Block CV Predicted Sessions")
    ax2.set_title(f"B. Out-of-Fold Parity ({sup['champion_regressor']}: R²={sup['regression_leaderboard'][0]['spatial_cv_r2']})", fontweight="bold", fontsize=10.5)
    ax2.legend(fontsize=8.5)
    ax2.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_regression_and_leakage_benchmark.png"))
    plt.close(fig)

    # Figure 2: Multi-Class ROC Curves + Confusion Matrix
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.0), dpi=200)
    colors = ["#64748b", "#d97706", "#059669"]
    for idx, (label, d) in enumerate(sup["roc_curves"].items()):
        ax1.plot(d["fpr"], d["tpr"], lw=2.2, color=colors[idx], label=f"{label.split(':')[0]} (AUC = {d['auc']})")
    ax1.plot([0, 1], [0, 1], "--", color="#cbd5e1", lw=1.4)
    ax1.set_xlabel("False Positive Rate (1 - Specificity)")
    ax1.set_ylabel("True Positive Rate (Sensitivity)")
    ax1.set_title("A. Multi-Class One-vs-Rest ROC Curves", fontweight="bold", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(alpha=0.25)

    cm = np.array(sup["confusion_matrix"]["matrix"])
    labels_cm = sup["confusion_matrix"]["labels"]
    im = ax2.imshow(cm, cmap="Greens")
    ax2.set_xticks(range(3))
    ax2.set_yticks(range(3))
    ax2.set_xticklabels(labels_cm, fontsize=8.5)
    ax2.set_yticklabels(labels_cm, fontsize=8.5)
    ax2.set_xlabel("Predicted Viability Tier")
    ax2.set_ylabel("True Viability Tier")
    ax2.set_title("B. Spatial CV Out-of-Fold Confusion Matrix", fontweight="bold", fontsize=10.5)
    for i in range(3):
        for j in range(3):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center", fontweight="bold",
                     color="white" if cm[i, j] > 350 else "#0f172a")
    plt.colorbar(im, ax=ax2, fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_classification_roc_and_confusion.png"))
    plt.close(fig)

    # Figure 3: Unsupervised 2D PCA Clusters + K-Means Optimization
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.0), dpi=200)
    c_pal = ["#0284c7", "#059669", "#7c3aed", "#ea580c"]
    arch_names = [
        "Transit & Highway Corridor", "Commercial & Mall Dwell Hub",
        "Institutional & Workplace Zone", "Suburban & Residential Catchment"
    ]
    sc_pts = unsup["pca"]["scatter_points"]
    for cid in range(4):
        sub = [p for p in sc_pts if p["cluster_id"] == cid]
        ax1.scatter([p["pc1"] for p in sub], [p["pc2"] for p in sub], s=22, alpha=0.72, color=c_pal[cid], label=arch_names[cid])
    ax1.set_xlabel(f"PC1 ({unsup['pca']['explained_variance_pct'][0]}% Variance)")
    ax1.set_ylabel(f"PC2 ({unsup['pca']['explained_variance_pct'][1]}% Variance)")
    ax1.set_title("A. Unsupervised 2D PCA Urban Charging Archetypes", fontweight="bold", fontsize=10.5)
    ax1.legend(fontsize=8)
    ax1.grid(alpha=0.25)

    sw = unsup["kmeans"]["sweep"]
    ks = [s["k"] for s in sw]
    ax2.plot(ks, [s["silhouette"] for s in sw], "o-", color="#059669", lw=2.2, label="Silhouette Score")
    ax2.set_xlabel("Number of Clusters (K)")
    ax2.set_ylabel("Silhouette Score", color="#059669")
    ax2.set_title("B. K-Means Cluster Cardinality Optimization (K = 2..9)", fontweight="bold", fontsize=10.5)
    ax2.grid(alpha=0.25)
    ax2_r = ax2.twinx()
    ax2_r.plot(ks, [s["inertia"] / 1000.0 for s in sw], "s--", color="#4f46e5", lw=1.8, label="Inertia (×10³)")
    ax2_r.set_ylabel("Within-Cluster Inertia (×10³)", color="#4f46e5")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_unsupervised_pca_and_kmeans.png"))
    plt.close(fig)

    # Figure 4: Global Permutation Importance + Centaurus Mall Local Shapley
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2), dpi=200)
    perm = xai["permutation_importance"][:12][::-1]
    ax1.barh([p["label"] for p in perm], [p["importance_mean"] for p in perm],
             xerr=[p["importance_std"] for p in perm], color="#4f46e5", alpha=0.88)
    ax1.set_xlabel("Mean Decrease in R² When Feature Shuffled")
    ax1.set_title("A. Global Permutation Feature Importance (±1σ)", fontweight="bold", fontsize=10.5)
    ax1.grid(axis="x", alpha=0.25)

    cent_shap = xai["sample_local_shapley"]["ISB_01"]["top_contributions"][:10][::-1]
    vals = [s["shap_value"] for s in cent_shap]
    ax2.barh([s["label"] for s in cent_shap], vals, color=["#059669" if v >= 0 else "#e11d48" for v in vals])
    ax2.axvline(0, color="#334155", lw=1)
    ax2.set_xlabel("Local Shapley Contribution φ (Δ Sessions/Day)")
    ax2.set_title(f"B. Local Shapley Waterfall — Centaurus Mall (Pred={xai['sample_local_shapley']['ISB_01']['prediction']})", fontweight="bold", fontsize=10.5)
    ax2.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_xai_permutation_and_shapley.png"))
    plt.close(fig)
    print("Generated 4 publication-grade high-DPI figures in reports/figures/")


def build_executed_notebook():
    code_cells_spec = [
        (
            "# GeoAI & Multi-Paradigm Machine Learning Platform for Urban EV Charging Infrastructure\n"
            "### Spatio-Temporal Demand Regression, Multi-Class Viability Classification, Unsupervised Urban Archetypes, Shapley XAI & Robust Optimization\n"
            "**Study Area:** Islamabad–Rawalpindi Metropolitan Corridor (UTM Zone 43N / `EPSG:32643`)  \n"
            "**Department:** SCEE / IGIS, National University of Sciences and Technology (NUST), Islamabad  \n"
            "**Team Members:** Muhammad Ali Sohail (`472381`), Ruba Fatima (`455168`), Meha Almas (`463142`)",
            None
        ),
        (
            "## 1. Load Multi-Scale Spatio-Temporal GeoAI Datasets\n"
            "Inspecting the **1,640 spatial micro-zones & flagship hubs** (34 features) and **11,520 hourly temporal charging load observations**.",
            "import os, json, pickle\n"
            "import numpy as np\n"
            "import pandas as pd\n\n"
            "BASE_DIR = 'D:/SDSS_LABS/ev_charging_ml_platform'\n"
            "df_zones = pd.read_csv(f'{BASE_DIR}/data/scored_spatial_ev_zones.csv')\n"
            "df_hourly = pd.read_csv(f'{BASE_DIR}/data/hourly_ev_load_sessions.csv')\n"
            "print(f'Spatial Micro-Zones Dataset : {df_zones.shape[0]:,} zones x {df_zones.shape[1]} attributes')\n"
            "print(f'Hourly Temporal Load Dataset: {df_hourly.shape[0]:,} records x {df_hourly.shape[1]} attributes')\n"
            "print('\\nFlagship Landmarks Preview:')\n"
            "print(df_zones[df_zones['is_flagship']==1][['site_id','name','arterial_adt_traffic','daily_charging_sessions','pred_sessions_mean','pred_sessions_q05','pred_sessions_q95','cluster_archetype']].head(8).to_string(index=False))"
        ),
        (
            "## 2. Automated Preprocessing, Mutual Information & RFECV Feature Selection\n"
            "Reviewing `KNNImputer` missing-data recovery, Mutual Information rankings, and `RFECV` optimal feature subset selection.",
            "with open(f'{BASE_DIR}/artifacts/unsupervised_and_features.json', 'r') as f:\n"
            "    art_unsup = json.load(f)\n\n"
            "print('Imputed Sensor Missing Values:', art_unsup['missing_audit_imputed'])\n"
            "print(f\"RFECV Optimal Feature Subset : {art_unsup['rfecv']['optimal_n_features']} features (Peak CV R2 = {max(art_unsup['rfecv']['mean_cv_r2']):.4f})\")\n"
            "print('\\nTop 10 Features by Information-Theoretic Mutual Information:')\n"
            "print(pd.DataFrame(art_unsup['feature_ranking'][:10]).to_string(index=False))"
        ),
        (
            "## 3. Unsupervised Learning: PCA, K-Means Urban Archetypes, DBSCAN & IsolationForest Anomalies",
            "print('PCA Top-5 Explained Variance (%):', art_unsup['pca']['explained_variance_pct'][:5])\n"
            "print('PCA Cumulative Variance (5 PCs) :', art_unsup['pca']['cumulative_variance_pct'][4], '%')\n"
            "print('\\nDiscovered K-Means Urban Charging Archetypes:')\n"
            "print(pd.DataFrame(art_unsup['kmeans']['cluster_profiles']).to_string(index=False))\n"
            "print(f\"\\nIsolationForest Grid-Bottleneck Hotspots Flagged: {art_unsup['anomalies']['total_grid_bottlenecks']}\")"
        ),
        (
            "## 4. 10-Model Supervised Regression Zoo & Spatial Leakage Audit\n"
            "Comparing **5-Fold Spatial Block Cross-Validation** against **Random 5-Fold Cross-Validation** across 10 ML model families + Conformalized Quantile Regression (CQR).",
            "with open(f'{BASE_DIR}/artifacts/supervised_metrics.json', 'r') as f:\n"
            "    art_sup = json.load(f)\n\n"
            "df_reg_lb = pd.DataFrame(art_sup['regression_leaderboard'])\n"
            "print('=== 10-MODEL REGRESSION LEADERBOARD ===')\n"
            "print(df_reg_lb[['model','spatial_cv_r2','random_cv_r2','leakage_gap_r2','rmse','mae','mape_pct']].to_string(index=False))\n"
            "print('\\nConformalized Quantile Uncertainty Metrics (90% Target):', art_sup['uncertainty_metrics'])"
        ),
        (
            "## 5. 8-Model Multi-Class Viability Classification & 24-Hour Temporal Forecaster",
            "df_cls_lb = pd.DataFrame(art_sup['classification_leaderboard'])\n"
            "print('=== 8-MODEL MULTI-CLASS CLASSIFICATION LEADERBOARD ===')\n"
            "print(df_cls_lb.to_string(index=False))\n"
            "print('\\n=== 24-HOUR TEMPORAL CHARGING LOAD & OVERLOAD FORECASTER ===')\n"
            "print(art_sup['temporal_hourly_metrics'])\n"
            "print('\\n=== MULTI-DOMAIN FEATURE ABLATION STUDY ===')\n"
            "print(pd.DataFrame(art_sup['ablation_study']).to_string(index=False))"
        ),
        (
            "## 6. Explainable AI (Shapley Attribution) & Uncertainty-Aware Robust Gurobi Siting",
            "with open(f'{BASE_DIR}/artifacts/xai_and_optimization.json', 'r') as f:\n"
            "    art_xai = json.load(f)\n\n"
            "cent = art_xai['sample_local_shapley']['ISB_01']\n"
            "print(f\"Local Shapley Waterfall for Centaurus Mall (ISB_01): Base={cent['base_value']} -> Exact Pred={cent['prediction']}\")\n"
            "print(pd.DataFrame(cent['top_contributions'][:8])[['label','value','shap_value']].to_string(index=False))\n\n"
            "opt_rob = art_xai['optimization_benchmarks']['robust_q95_220m']\n"
            "print(f\"\\nRobust Q95 Gurobi Siting (Budget PKR 220M): {opt_rob['hubs_selected']} Hubs, {opt_rob['total_chargers']} Plugs, Reserved Grid={opt_rob['total_reserved_grid_kw']} kW\")\n"
            "print(pd.DataFrame(opt_rob['selected_hubs'])[['site_id','name','installed_chargers','ml_pred_mean','ml_pred_q95','reserved_grid_kw','nearest_substation']].to_string(index=False))"
        )
    ]

    nb_cells = []
    exec_ns = {}
    exec_counter = 1

    for md_text, py_code in code_cells_spec:
        if md_text:
            nb_cells.append({
                "cell_type": "markdown",
                "metadata": {},
                "source": [line + "\n" for line in md_text.split("\n")]
            })
        if py_code:
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                exec(py_code, exec_ns)
            out_str = buf.getvalue()
            nb_cells.append({
                "cell_type": "code",
                "execution_count": exec_counter,
                "metadata": {},
                "outputs": [{
                    "name": "stdout",
                    "output_type": "stream",
                    "text": [line + "\n" for line in out_str.rstrip("\n").split("\n")]
                }],
                "source": [line + "\n" for line in py_code.split("\n")]
            })
            exec_counter += 1

    nb_obj = {
        "cells": nb_cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.14.2"}
        },
        "nbformat": 4,
        "nbformat_minor": 5
    }
    with open(NB_PATH, "w", encoding="utf-8") as f:
        json.dump(nb_obj, f, indent=2)
    print(f"Executed Jupyter Notebook saved -> {NB_PATH}")


if __name__ == "__main__":
    generate_publication_figures()
    build_executed_notebook()
