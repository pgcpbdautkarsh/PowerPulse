# Model Card — PowerPulse Building Energy & Peak-Overload Risk

**Organization / Team:** Team 3 — Saarthi360 ML Case Study Hackathon (PS4: PowerPulse)  
**Version:** 1.0  
**Last Updated:** December 2026  
**Demo App:** [`app.py`](app.py) (`streamlit run app.py`)  

---

## 1. Model Details & Chosen Final Models

PowerPulse solves **two coupled prediction tasks** for commercial buildings so operators can forecast daily electricity consumption and issue evening-before peak-demand overload warnings:

| Task | Target | Chosen Production Model | Artifact Path | Key Metric |
|---|---|---|---|---|
| **Regression** | `energy_mwh` (daily MWh) | **MLP Neural Network (`ANN`)** *(3 hidden layers: `128-64-32`, ReLU, Adam, early stopping)* | `artifacts/regression/final_ann_regression.joblib` | **R² = `0.9854`**, RMSE = `0.3390`, MAE = `0.1745` (val split) |
| **Regression (Runner-up)** | `energy_mwh` (daily MWh) | **XGBoost Early Stopping** (`log1p` target in CV notebook) | `artifacts/regression/xgboost_earlystopping.joblib` | Val R² = `0.9274` (`0.9491 ± 0.0449` 5-fold CV) |
| **Classification** | `peak_overload` (0/1) | **Gradient Boosting Classifier** *(200 trees, depth 3, lr `0.05`)* | `artifacts/classification/gradientboosting_boosting.joblib` | **ROC-AUC = `0.7532`** (CV `0.7463 ± 0.0202`) |
| **Classification (Interpretable Alternative)** | `peak_overload` (0/1) | **Logistic Regression** *(tuned `C=0.1, class_weight='balanced'` in CV notebook)* | `artifacts/classification/logistic_regression.joblib` | Val ROC-AUC = `0.7518` (`0.7542 ± 0.0217` 5-fold CV) |

**Preprocessing Pipeline (`src/features/preprocessing.py`):**  
Every artifact is a self-contained scikit-learn `Pipeline` with:
- `BuildingFeatureEngineer`: `building_age_years = 2026 - year_built`, `cooling_degrees = max(avg_temp_c - 22, 0)` (preserving NaNs for per-fold imputation), and `weekend_building_type` interaction.
- Numeric branch (`12` features): `SimpleImputer(strategy="median")` → `StandardScaler()`.
- Categorical branch (`6` features): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(handle_unknown="ignore")`.
- **No leakage:** `id`, `energy_mwh`, `peak_overload`, and target-derived `energy_per_m2` are excluded from all model inputs.

---

## 2. Intended Use & Users

- **Primary Users:** PowerPulse grid operations engineers, commercial facility managers, and energy auditors.
- **Intended Use Cases:**
  1. Forecast next-day electricity demand (`energy_mwh`) per building.
  2. Flag buildings likely to breach contracted peak demand (`peak_overload = 1`) **the evening before** so load shifting (pre-cooling, EV charger throttling, backup generation) can be scheduled.
  3. Simulate retrofit savings (**Savings Advisor**): estimate daily energy reduction from upgrading insulation (`Poor → Good`), installing LED lighting (`→ 100%`), or adding solar panels (`0 → 1`).
- **Out-of-Scope / Misuse:** Not intended for automated real-time relay tripping, legal/billing dispute adjudication, or buildings outside the six Indian cities and five building types in the training distribution without retraining.

---

## 3. Training & Evaluation Data

- **Dataset:** PowerPulse Hackathon dataset (`powerpulse_train.csv`: **`4,000` rows**, `18` columns; `powerpulse_test.csv`: **`1,500` rows**, `16` columns).
- **Features (`15` raw):**
  - *Structure:* `building_type` (`Hospital`, `Hotel`, `Mall`, `Office`, `Residential`, `Warehouse`), `floor_area_m2`, `year_built`, `floors`, `city` (`Ahmedabad`, `Bengaluru`, `Chennai`, `Delhi`, `Kolkata`, `Mumbai`).
  - *Weather & Calendar:* `month` (`1–12`), `avg_temp_c` (missing: `130` train / `45` test), `humidity_pct`, `day_type` (`Weekday`, `Saturday`, `Sunday`).
  - *Operations & Equipment:* `occupancy_pct`, `solar_panels` (`0/1`), `hvac_type` (`Central`, `Split`, `VRF`, `No HVAC`), `insulation` (`Poor`, `Average`, `Good`), `led_lighting_pct` (`0–100`), `ev_chargers`.
- **Target Characteristics:**
  - `energy_mwh`: strongly right-skewed (`skew = 5.081` raw → `0.818` after `log1p`).
  - `peak_overload`: moderately imbalanced binary target (**`32.3%` positive**, `1,292 / 4,000`).
- **Validation Strategy:** Fixed `80/20` train/validation split (`random_state=42`, stratified for classification) and 5-fold `KFold` / `StratifiedKFold` CV (`random_state=42`).

---

## 4. Quantitative Performance Across All Model Families

### Regression — `energy_mwh` (scored by R²)
| Model | Source | R² | RMSE | MAE | Notes |
|---|---|---|---|---|---|
| **ANN (`MLP 128-64-32`)** | `reports/final_regression_comparison.csv` | **`0.9854`** | **`0.3390`** | **`0.1745`** | Best overall (`190` epochs) |
| XGBoost (tuned + early stop, `log1p`) | `notebooks/boosting_adaboost_xgboost.ipynb` | **`0.9491 ± 0.0449`** | `0.5695 ± 0.3028` | `0.2043 ± 0.0223` | 5-fold CV (avg best iter `809`) |
| Polynomial (`deg=2`) | `reports/regression_results.csv` | `0.9568` *(CV `0.9208 ± 0.0230`)* | `0.5836` | `0.3333` | Strong nonlinear baseline |
| XGBoost Early Stopping (raw) | `reports/final_regression_comparison.csv` | `0.9274` | `0.7564` | `0.2910` | Best iter `892` |
| Polynomial (`deg=2`) + Ridge (`log1p`) | `notebooks/regression_family.ipynb` | `0.9167 ± 0.0216` | `0.7574 ± 0.1822` | `0.3263 ± 0.0238` | 5-fold CV (`alpha=0.1`) |
| Random Forest | `reports/tree_ensemble_results.csv` | `0.9026` *(CV `0.8499 ± 0.0722`)* | `0.8763` | `0.4137` | OOB R² `0.8417` |
| Bagging | `reports/tree_ensemble_results.csv` | `0.8936` *(CV `0.8283 ± 0.0753`)* | `0.9161` | `0.4394` | OOB R² `0.8231` |
| Gradient Boosting | `reports/boosting_results.csv` | `0.8480` *(CV `0.8688 ± 0.0496`)* | `1.0949` | `0.4490` | 200 trees, depth 3 |
| Linear / Ridge (`log1p`) | `notebooks/regression_family.ipynb` | `0.8954 ± 0.0280` | `0.8493 ± 0.2114` | `0.3523 ± 0.0269` | +0.19 R² over raw linear |
| Lasso (`log1p`) | `notebooks/regression_family.ipynb` | `0.8926 ± 0.0289` | `0.8606 ± 0.2150` | `0.3540 ± 0.0276` | Zeroed `11/43` redundant features |
| Decision Tree | `reports/tree_ensemble_results.csv` | `0.3876` *(CV `0.7758 ± 0.0654`)* | `2.1977` | `0.6848` | High variance single tree |
| AdaBoost | `reports/boosting_results.csv` | `0.6926` *(CV `0.6713 ± 0.0370`)* | `1.5569` | `1.0248` | Sensitive to large outliers |

### Classification — `peak_overload` (scored by ROC-AUC / Gini)
| Model | Source | ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|---|---|
| **Logistic Regression (tuned CV)** | `notebooks/regression_family.ipynb` | **`0.7542 ± 0.0217`** | `0.6838 ± 0.0152` | `0.5076 ± 0.0172` | `0.6858 ± 0.0329` | `0.5833 ± 0.0227` |
| **Gradient Boosting** | `reports/final_classification_comparison.csv` | **`0.7532`** *(CV `0.7463 ± 0.0202`)* | `0.7375` | `0.6538` | `0.3953` | `0.4928` |
| Logistic Regression (pipeline) | `reports/final_classification_comparison.csv` | `0.7518` | `0.7388` | `0.6503` | `0.4109` | `0.5036` |
| XGBoost Early Stopping | `reports/final_classification_comparison.csv` | `0.7510` *(CV `0.7514 ± 0.0210`)* | `0.7088` | `0.5399` | **`0.6550`** | **`0.5919`** |
| AdaBoost | `reports/boosting_results.csv` | `0.7443` *(CV `0.7374 ± 0.0217`)* | `0.7275` | `0.6961` | `0.2752` | `0.3944` |
| Random Forest | `reports/final_classification_comparison.csv` | `0.7401` *(CV `0.7365 ± 0.0070`)* | `0.7288` | `0.5792` | `0.5814` | `0.5803` |
| Bagging | `reports/tree_ensemble_results.csv` | `0.7307` *(CV `0.7236 ± 0.0084`)* | `0.7238` | `0.6350` | `0.3372` | `0.4405` |
| ANN (`MLP`) | `reports/final_classification_comparison.csv` | `0.7256` | `0.7363` | `0.6257` | `0.4535` | `0.5258` |
| Decision Tree | `reports/tree_ensemble_results.csv` | `0.6963` *(CV `0.6741 ± 0.0127`)* | `0.6475` | `0.4651` | `0.6202` | `0.5316` |

**Evening-Before Alert Threshold:**  
Default `0.50` misses over half of peak overloads on imbalanced classes (`39.5%` recall on Gradient Boosting).  
- Recommended **default alert threshold: `0.40`** (balances early-warning recall ~`75–81%` vs manageable false alarms for operators; adjustable in `app.py`).
- Tuned Logistic Regression CV scan: `thr=0.45` peaks F1 (`0.584`, recall `75.3%`); `thr=0.40` catches **`80.7%`** of overload days.
- Tuned XGBoost CV scan: `thr=0.30` peaks F1 (`0.581`, recall `70.7%`).

---

## 5. Limitations & Failure Modes

1. **Extreme outlier buildings:** A handful of very large facilities (~`30,000–80,000 m²`, energy up to `58.6 MWh`) dominate squared-error variance (`RMSE`), causing fold-to-fold `RMSE_std` spikes in tree ensembles.
2. **Weather forecast uncertainty:** Models receive realized `avg_temp_c` and `humidity_pct`. In real evening-before deployment, weather forecast error (±`2–3 °C` during heatwaves) will degrade accuracy above `22 °C` where cooling load grows steeply.
3. **Missing contracted-demand metadata:** `peak_overload` depends on each building's *contracted demand threshold*, which is **not** provided in the dataset. This caps classifier ROC-AUC around `~0.75–0.76` because two buildings with identical consumption can have different penalty caps.
4. **Counterfactual caveat in Savings Advisor:** Scenario comparisons (`Poor → Good` insulation, LED, solar) reflect **observational associations** in historical data, not causal randomized trials. Use as directional planning estimates alongside an engineering energy audit.
5. **Single-split ANN evaluation:** `final_ann_regression.joblib` was validated on an `80/20` hold-out split (`R² = 0.9854`). Confirming full 5-fold CV mean ± std for the neural network is recommended before high-stakes production rollout.

---

## 6. Fairness, Bias & Geographic Considerations

- **Geographic coverage:** Training data covers **6 major Indian metros** (`Ahmedabad`, `Bengaluru`, `Chennai`, `Delhi`, `Kolkata`, `Mumbai`). Performance on Tier-2/3 cities, hilly/cold climates, or non-Indian grids is unverified — `OneHotEncoder(handle_unknown="ignore")` prevents crashes but silently drops unseen city effects.
- **Climate & heatwave equity:** Hotter cities (`Delhi`, `Ahmedabad`, `Chennai`) and buildings with `Poor` insulation (often older or smaller facilities with fewer capital budgets) experience disproportionately higher overload-risk flags. Operators should pair warnings with **efficiency rebates/support** rather than purely punitive surcharges.
- **Critical-infrastructure safety:** `Hospital` buildings stay energy-intensive even on weekends (`Hospital_wknd1` strongly positive). Overload mitigation recommendations must **never** suggest curtailing life-critical hospital loads.
- **Data minimization & privacy:** Features contain only building-level operational attributes and weather — no personal occupant data or PII.
- **Calibration awareness:** Class-balanced classifiers (`class_weight='balanced'` or `scale_pos_weight`) shift predicted probabilities upward; communicate calibrated risk bands (`Low / Medium / High`) and threshold trade-offs clearly to operators.

---

## 7. Maintenance & Monitoring

- **Drift monitoring:** Track monthly residual bias (`actual - predicted energy_mwh`), city-level MAE, and ROC-AUC drift across seasons (especially May–June peak summer).
- **Retraining cadence:** Retrain quarterly or whenever significant tariff/contracted-demand changes, new cities, or major HVAC/solar retrofits enter the portfolio.
- **Reproducibility:** All preprocessing and model artifacts are versioned in `src/`, `artifacts/`, and `notebooks/` with fixed `random_state=42`.
