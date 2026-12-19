# ⚡ GeoAI & Multi-Paradigm Machine Learning Platform — Urban EV Charging Infrastructure
### *Spatio-Temporal Demand Regression, Risk Classification, Unsupervised Urban Archetypes, Shapley XAI & Robust Optimization*

**Study Area:** Islamabad–Rawalpindi Metropolitan Corridor (`EPSG:32643` / UTM Zone 43N)  
**Department:** SCEE / IGIS, National University of Sciences and Technology (NUST), Islamabad  
**Team Members:** Muhammad Ali Sohail (`472381`), Ruba Fatima (`455168`), Meha Almas (`463142`)

---

## 🚀 Start the Live Running Website

Double-click **`LAUNCH_WEBSITE.bat`** or run:
```powershell
cd "D:\SDSS_LABS\ev_charging_ml_platform"
python -m uvicorn app.server:app --host 127.0.0.1 --port 8050
```
Open **[http://127.0.0.1:8050](http://127.0.0.1:8050)** in your browser.

---

## 📂 Project Architecture

```text
ev_charging_ml_platform/
├── LAUNCH_WEBSITE.bat                          # 1-Click Windows Web Server Launcher
├── app/
│   ├── server.py                               # Live FastAPI REST Inference Backend (8 API Endpoints)
│   └── static/
│       ├── index.html                          # 7-Tab Single-Page Interactive GeoAI Studio
│       ├── styles.css                          # Modern Academic & Engineering UI Styling
│       └── app.js                              # Leaflet Map, Chart.js, Live Shapley, Batch & Gurobi UI
├── data/
│   ├── raw_spatial_ev_zones.csv                # 1,640 spatial micro-zones & flagships (raw with sensor NaNs)
│   ├── clean_engineered_ev_zones.csv           # KNN-imputed + 34 engineered features + PCA/Clusters
│   ├── scored_spatial_ev_zones.csv             # Full ML predictions, CQR 90% intervals & Tier probabilities
│   ├── hourly_ev_load_sessions.csv             # 11,520 hourly temporal charging load observations
│   ├── iesco_substations.geojson               # 15 IESCO 132kV primary grid substations
│   └── road_corridors.geojson                  # 8 arterial highway & expressway corridors
├── models/
│   ├── unsupervised_bundle.pkl                 # KNNImputer, Scalers, PCA, K-Means, IsolationForest
│   ├── regression_zoo.pkl                      # All 10 trained Regressors + Stacking Meta-Ensemble
│   ├── classification_zoo.pkl                  # All 8 trained Classifiers + Stacking Meta-Classifier
│   ├── quantile_models.pkl                     # Conformalized Quantile Regressors (Q05, Q50, Q95 + CQR offset)
│   ├── hourly_load_models.pkl                  # 24-Hour Temporal Load & Transformer Overload Forecasters
│   └── xai_background.pkl                      # Stratified Shapley background matrix
├── artifacts/
│   ├── unsupervised_and_features.json          # RFECV, Mutual Info, PCA, K-Means, DBSCAN, Anomalies
│   ├── supervised_metrics.json                 # Leaderboards, ROC/PR, Confusion, Learning/Validation, Ablation
│   └── xai_and_optimization.json               # Permutation Imp, PDP/ICE curves, Shapley & Robust Gurobi
├── reports/figures/
│   ├── fig1_regression_and_leakage_benchmark.png
│   ├── fig2_classification_roc_and_confusion.png
│   ├── fig3_unsupervised_pca_and_kmeans.png
│   └── fig4_xai_permutation_and_shapley.png
├── notebooks/
│   └── EV_Charging_Complete_ML_Pipeline.ipynb  # Fully executed Master ML Jupyter Notebook
└── ML_COMPLETE_MANUAL_AND_VIVA_GUIDE.md        # Equations, Demo Walkthrough, & 10 ML Viva Q&As
```

---

## 🏆 Key Verified Machine Learning Benchmarks
- **Champion Regressor (`Stacking Meta-Ensemble`):** 5-Fold Spatial Block CV **$R^2 = 0.9174$**, `RMSE = 10.90`, `MAE = 8.70` sessions/day.
- **Spatial Leakage Audit:** Quantified `+0.0424 R²` optimistic leakage inflation in Deep MLP and `+0.0275 R²` in RBF-SVR under naive Random CV.
- **Conformalized Uncertainty (`Split CQR`):** Out-of-Fold Spatial Coverage **`88.5%`** (90% target).
- **Champion Classifier (`Stacking Meta-Classifier`):** Multi-Class One-vs-Rest **ROC-AUC = `0.9459`**, Accuracy = `84.33%`, Macro-F1 = `79.16%`.
- **24-Hour Temporal Load Forecaster ($N = 11,520$):** Test **$R^2 = 0.9739$**, Peak Transformer Overload Alert **ROC-AUC = `0.9961`**.
