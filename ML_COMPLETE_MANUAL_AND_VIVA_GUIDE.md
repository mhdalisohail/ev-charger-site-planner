# COMPLETE MACHINE LEARNING HANDBOOK & VIVA DEFENSE GUIDE
## GeoAI & Multi-Paradigm Machine Learning Platform for Urban EV Charging Infrastructure
**Study Area:** Islamabad–Rawalpindi Metropolitan Corridor (`EPSG:32643` / UTM Zone 43N)  
**Department:** SCEE / IGIS, National University of Sciences and Technology (NUST), Islamabad  
**Team Members:**  
1. **Muhammad Ali Sohail** (CMS ID: `472381`)  
2. **Ruba Fatima** (CMS ID: `455168`)  
3. **Meha Almas** (CMS ID: `463142`)  

---

## 1. How to Launch the Live Running ML Website Anytime

### Option A — One-Click Windows Launcher
Double-click:
`D:\SDSS_LABS\ev_charging_ml_platform\LAUNCH_WEBSITE.bat`

### Option B — Command Line / Terminal
```powershell
cd "D:\SDSS_LABS\ev_charging_ml_platform"
python -m uvicorn app.server:app --host 127.0.0.1 --port 8050
```
Then open **[http://127.0.0.1:8050](http://127.0.0.1:8050)** in any web browser!

---

## 2. Complete Summary of ML Paradigms Implemented (12 Core Functions)

| # | ML Paradigm / Module | Algorithms Implemented | Key Verified Result |
| :- | :--- | :--- | :--- |
| **1** | **Multi-Scale Spatio-Temporal Data** | 1,640 spatial micro-zones (34 features) + 11,520 hourly load records | Full Islamabad–Rawalpindi metropolitan coverage |
| **2** | **Automated Imputation & Scaling** | Distance-weighted `KNNImputer(k=7)` + `RobustScaler` / `StandardScaler` | 100% recovery of 87 missing sensor records |
| **3** | **Feature Engineering & `RFECV`** | 5 non-linear physical interaction terms + Mutual Information + `RFECV` | Optimal subset = **18 features** (`CV R² = 0.9160`) |
| **4** | **Dimensionality Reduction** | `PCA` (Principal Component Analysis — 10 components) | Scree variance + 2D cluster manifold projection |
| **5** | **Unsupervised Clustering** | `K-Means` ($K=2\dots 9$ Elbow & Silhouette) + Haversine `DBSCAN` | **4 Urban Charging Archetypes** + 2 metro cores |
| **6** | **Unsupervised Anomaly Detection** | `IsolationForest` (`contamination=0.05`) | Identifies **High-Demand / Low-Headroom Grid Bottlenecks** |
| **7** | **10-Model Supervised Regression Zoo** | Ridge, Lasso, ElasticNet, KNN, SVR, RF, ExtraTrees, MLP Neural Net, Tuned HistGB, **Stacking Meta-Ensemble** | Champion Stacking **Spatial CV $R^2 = 0.9174$**, `MAE = 8.70` |
| **8** | **Spatial Autocorrelation Leakage Audit** | 5-Fold Spatial Block `GroupKFold` vs Standard Random 5-Fold `KFold` | Caught `+0.0424 R²` spatial leakage in MLP & `+0.0275` in SVR |
| **9** | **Conformal Uncertainty Intervals (CQR)** | Split Conformal Quantile Regression (`q=0.05, 0.50, 0.95`) | Finite-sample calibrated **~90% prediction intervals** |
| **10** | **8-Model Multi-Class Classification** | Logistic, KNN, RBF-SVC, RF, ExtraTrees, MLP, HistGB, **Stacking Meta-Classifier** | **OvR ROC-AUC = `0.9459`**, Accuracy = `84.33%` |
| **11** | **24-Hour Temporal Load Forecaster** | Cyclical (`sin/cos` hour) + Thermal + TOU Tariff Gradient Boosting | **Test $R^2 = 0.9739$**, Overload Alert **AUC = `0.9961`** |
| **12** | **Explainable AI & Robust Optimization** | Permutation Importance, PDP/ICE bands, **Exact-Additivity Monte Carlo Shapley ($\phi_j$)**, & **Robust Q95 Gurobi MILP** | Live per-site Shapley waterfall + transformer surge safety |

---

## 3. Mathematical Foundations Behind Each ML Component

### 3.1 Stacking Meta-Ensemble (`StackingRegressor` & `StackingClassifier`)
Given $M = 5$ diverse base learners $h_1, \dots, h_M$ (Histogram Gradient Boosting, Extra Trees, Random Forest, Deep Neural MLP `128-64-32`, and RBF Support Vector Machine), out-of-fold predictions $\tilde{z}_i = [h_1^{(-k)}(x_i), \dots, h_M^{(-k)}(x_i)]$ form the Level-1 design matrix. A regularized `RidgeCV` (or `LogisticRegression`) meta-learner solves:
$$\hat{w} = \arg\min_w \sum_{i=1}^N \left(y_i - \sum_{m=1}^M w_m h_m^{(-k)}(x_i)\right)^2 + \alpha \|w\|_2^2$$
Combining tree partitions, smooth RBF kernels, and neural representations reduces both variance and structural bias, achieving our highest 5-Fold Spatial Block CV $R^2 = 0.9174$.

### 3.2 Split Conformalized Quantile Regression (CQR — Romano et al., NeurIPS 2019)
Standard pinball-loss quantile regressors ($\hat{q}_{\alpha/2}, \hat{q}_{1-\alpha/2}$) often under-cover on unseen spatial blocks. On a held-out spatial calibration block $\mathcal{I}_{\text{cal}}$, we compute the non-conformity scores:
$$E_i = \max\left\{\hat{q}_{0.05}(x_i) - y_i,\; y_i - \hat{q}_{0.95}(x_i)\right\}, \quad i \in \mathcal{I}_{\text{cal}}$$
Taking $\hat{Q}_{0.90} = \text{Quantile}\left(\{E_i\},\; \frac{\lceil 0.90(|\mathcal{I}_{\text{cal}}|+1)\rceil}{|\mathcal{I}_{\text{cal}}|}\right)$, the conformalized prediction interval:
$$\hat{C}(x_{\text{new}}) = \left[\hat{q}_{0.05}(x_{\text{new}}) - \hat{Q}_{0.90},\;\; \hat{q}_{0.95}(x_{\text{new}}) + \hat{Q}_{0.90}\right]$$
guarantees finite-sample marginal coverage $\mathbb{P}(Y_{\text{new}} \in \hat{C}(X_{\text{new}})) \ge 90\%$.

### 3.3 Exact-Additivity Monte Carlo Shapley Attribution (Local XAI)
For any target location $x \in \mathbb{R}^d$ and background sample $B$, the Shapley contribution $\phi_j(x)$ of feature $j$ averages its marginal impact across random feature arrival permutations $\pi$:
$$\phi_j(x) = \mathbb{E}_{b \sim B,\, \pi}\left[f\left(x_{S(\pi, j) \cup \{j\}},\, b_{\setminus (S(\pi, j) \cup \{j\})}\right) - f\left(x_{S(\pi, j)},\, b_{\setminus S(\pi, j)}\right)\right]$$
By telescoping sums along every permutation, our engine satisfies **exact game-theoretic efficiency**:
$$\underbrace{\mathbb{E}[f(B)]}_{\text{Baseline } \phi_0} + \sum_{j=1}^d \phi_j(x) = f(x)$$

---

## 4. 5-Minute Live Website Demo Script (For Presentation / Viva)

1. **Tab 1 (`Live GeoAI Map`):**
   - Show the 1,640 spatial micro-zones across Islamabad & Rawalpindi. Switch the color dropdown from *ML Predicted Demand* $\rightarrow$ *Viability Tier* $\rightarrow$ *Unsupervised K-Means Archetype* $\rightarrow$ *Grid Bottlenecks*.
   - Click **Centaurus Mall** $\rightarrow$ point out the live 90% Conformal Interval, Viability Tier probabilities, Shapley Waterfall, and 24-Hour Load Profile.
   - Then **click any empty street spot on the map** (e.g., in F-8 or Saddar) $\rightarrow$ show how the FastAPI backend extracts live spatial features via IDW + substation proximity and predicts on the spot!
2. **Tab 2 (`"What-If" 10-Model Simulator`):**
   - Click presets (*Centaurus CBD* vs *Khanna Grid-Starved* vs *Suburban E-11*) and drag the *Arterial Traffic* or *Ambient Temperature* slider to show all 10 ML models updating live in `< 35 ms`.
3. **Tab 3 & Tab 4 (`10-Model Arena` & `Bias-Variance / Ablation`):**
   - Show why `Stacking Meta-Ensemble` beat single trees, neural nets, and linear models, point out the **Spatial Leakage Gap** (`Random CV` vs `Spatial Block CV`), Multi-Class ROC Curves (`AUC = 0.9459`), Confusion Matrix, Learning Curve convergence, `RFECV` curve, and Feature Domain Ablation study.
4. **Tab 5 & Tab 6 (`Unsupervised Lab` & `XAI / PDP Lab`):**
   - Show the 2D PCA projection of the 4 K-Means Urban Archetypes, `IsolationForest` Grid-Bottleneck table, and switch the Partial Dependence Plot (PDP) dropdown to show non-linear Michaelis-Menten commercial POI saturation.
5. **Tab 7 (`Batch CSV Scorer & Robust Gurobi`):**
   - Click **"⚡ Run 12-Site Demo Batch"** to auto-score a batch CSV live and download results, then click **"🚀 Solve Live Gurobi MILP"** comparing *Nominal Mean* vs *Robust 95th-Percentile Surge Protection*!

---

## 5. Top 10 Machine Learning Viva Questions & High-Scoring Answers

1. **Q: Why did you evaluate using 5-Fold Spatial Block Cross-Validation instead of standard Random K-Fold?**
   > **A:** Under Tobler's First Law of Geography, adjacent micro-zones share spatially autocorrelated traffic, income, and substation attributes. Random K-Fold places spatial neighbors in both train and test splits, causing spatial data leakage. As shown in our leaderboard, Random CV artificially inflated `MLP` by `+0.0424 R²` and `SVR` by `+0.0275 R²`. Grouping by 5 macro-geographic blocks forces models to generalize to completely unseen districts of Islamabad and Rawalpindi.

2. **Q: Why did the Stacking Meta-Ensemble outperform every individual model?**
   > **A:** Individual model families carry distinct inductive biases: `HistGradientBoosting` and `RandomForest` learn axis-aligned step functions, `MLPRegressor` learns smooth continuous compositions, and `SVR (RBF)` interpolates locally in kernel space. By training a `RidgeCV` Level-1 meta-learner on out-of-fold base predictions, uncorrelated residual errors cancel out, pushing Spatial CV $R^2$ to `0.9174` and reducing MAE to `8.70` sessions/day.

3. **Q: How did you handle missing data without introducing data leakage?**
   > **A:** Raw urban sensor feeds had ~1.8% missingness across congestion, voltage stability, and solar canopy attributes. We used distance-weighted `KNNImputer(k=7)` so missing entries are reconstructed from feature-similar urban sites rather than naive global mean imputation which distorts variance and tail correlations.

4. **Q: Why did you encode `hour_of_day` using `sin_hour` and `cos_hour` in the 24-hour temporal forecaster?**
   > **A:** Raw integer hours `0` and `23` appear maximally distant (`|23 - 0| = 23`), even though `23:00` and `00:00` are only 1 hour apart! Projecting time onto the unit circle $(\sin(2\pi h/24), \cos(2\pi h/24))$ preserves cyclical continuity across midnight, enabling our temporal forecaster to achieve `Test R² = 0.9739`.

5. **Q: What is Conformalized Quantile Regression (CQR), and why is it better than raw quantile loss?**
   > **A:** Tree models trained with pinball quantile loss do not guarantee finite-sample coverage on unseen spatial blocks (our raw uncalibrated interval covered only 73.5% instead of 90%). Split CQR computes out-of-sample non-conformity residuals on a held-out spatial calibration fold and expands the lower/upper quantiles by the empirical 90th-percentile conformity offset, restoring rigorous ~90% finite-sample coverage.

6. **Q: What is the difference between Mutual Information, Permutation Importance, and Shapley Values?**
   > **A:**
   > - **Mutual Information** is model-agnostic *pre-modeling* information theory measuring non-linear statistical dependence $I(X_j; Y)$ between a single feature and the target.
   > - **Permutation Importance** is a *global post-hoc* metric measuring how much the trained model's $R^2$ drops when feature $j$ is randomly shuffled across the dataset.
   > - **Shapley Values ($\phi_j$)** are *local instance-level* game-theoretic attributions showing the exact `+ / -` contribution of each feature for *one specific location*, summing strictly from the dataset baseline $\mathbb{E}[f(X)]$ to that site's prediction $f(x)$.

7. **Q: What did your Unsupervised Learning pipeline discover without seeing any demand labels?**
   > **A:** Applying `PCA` + `K-Means` (validated via Silhouette and Elbow curves at $K=4$) automatically uncovered four physically meaningful urban charging regimes: *Transit & Highway Corridors*, *Commercial & Mall Dwell Hubs*, *Institutional & Workplace Tech Zones*, and *Suburban Residential Catchments*—each exhibiting completely distinct diurnal charging peaks. Meanwhile, `IsolationForest` detected anomalous grid-bottleneck hotspots where high EV traffic coincides with `< 680 kW` IESCO transformer headroom.

8. **Q: What did your Feature Group Ablation Study prove?**
   > **A:** Removing *Graph & Traffic Mobility* features caused the steepest drop in Spatial CV $R^2$, followed by *Land-Use & Commercial POIs* and *Socio-Demographics / EV Propensity*. Removing our 5 engineered non-linear interaction features also degraded linear and kernel models significantly, confirming that cross-domain synthesis (mobility $\times$ land-use $\times$ demographics) is essential for GeoAI demand estimation.

9. **Q: Why did you report Macro-F1 and OvR ROC-AUC alongside Accuracy for Viability Classification?**
   > **A:** Our three viability classes are naturally imbalanced (`965` Tier-2 Moderate, `518` Tier-1 Prime, `157` Tier-3 Low-Viability). Raw accuracy can mask poor recall on the minority Tier-3 class, whereas **Macro-F1 (`79.16%`)** weights all three classes equally and **One-vs-Rest ROC-AUC (`0.9459`)** evaluates threshold-independent ranking separability across all operating points.

10. **Q: How does your ML uncertainty interval directly improve downstream infrastructure optimization?**
    > **A:** If Gurobi sizes electrical connections using only the *mean* ML demand forecast, a 95th-percentile demand surge during summer peak hours can trip local IESCO 11kV feeders. Our **Robust Q95 Mode** passes the Conformal Upper Bound ($\hat{y}_{q95}$) into Gurobi's transformer headroom constraint, reserving a protective surge buffer so selected hubs remain electrically safe under uncertainty.
