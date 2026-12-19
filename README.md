# ⚡ PowerPulse — Building Energy & Peak-Overload Risk (Team 3)

**Saarthi360 ML Case Study Hackathon · PS4: PowerPulse**

PowerPulse forecasts each commercial building's **daily energy consumption (`energy_mwh`)** and warns buildings likely to cross their contracted demand (**`peak_overload`**) the evening before.

### Scoring Metric (0–100)
```text
Leaderboard Score = 50 × R²(energy_mwh) + 50 × Gini(peak_overload)
where Gini = max(0, 2 × ROC_AUC − 1)
```
- **Baseline:** `60.3` (plain linear + logistic regression)
- **Checkpoint 3 Target:** `67.9`
- **Our Best Single-Family 5-Fold CV Estimate (Step 5 XGBoost):** **`72.59 / 100`** (`47.46 + 25.14`)
- **Our Best Cross-Family Blend Estimate (XGBoost + LogisticRegression):** **`72.88 / 100`** (`47.46 + 25.42`)

---

## 👥 Team 3
- **Garima Sahu** (Team Lead)
- Anuj Avinash Ghogare
- Barun Kumar Lal Das
- Hansal Tamrakar
- Rishika Rajiv Deshmukh
- Utkarsh Pankaj Tiwari

---

## 📂 Repository Structure
```text
PowerPulse/
├── README.md                          # Project summary, CV results & charts
├── powerpulse.ipynb                   # EDA & data cleaning notebook
├── powerpulse_train_cleaned.csv       # Cleaned training dataset
├── powerpulse_test_cleaned.csv        # Cleaned test dataset
├── notebooks/
│   ├── regression_family.ipynb        # Step 2 (leak-free pipeline) + Step 3 (full regression family)
│   └── boosting_adaboost_xgboost.ipynb # Step 5 (AdaBoost & XGBoost, CV-tuned + early stopping)
└── assets/
    ├── reg_raw_vs_log1p.png           # Raw vs log1p 5-fold CV R² comparison
    ├── reg_residuals_oof.png          # Out-of-fold residuals & actual vs predicted
    ├── ridge_top15_coefs.png          # Top 15 standardized Ridge (log1p) coefficients
    ├── logreg_roc_cm.png              # Logistic Regression ROC curve & confusion matrix
    ├── xgb_early_stopping.png         # XGBoost train vs val early stopping learning curves
    ├── xgb_feature_importance.png     # XGBoost Top 15 feature importances (both targets)
    └── xgb_roc_cm_residuals.png       # XGBoost OOF ROC, confusion matrix & residuals
```

---

## ✅ Progress Checklist
- [x] **Step 1 — EDA & Data Understanding** (`powerpulse.ipynb`, `powerpulse_train_cleaned.csv`, `powerpulse_test_cleaned.csv`)
- [x] **Step 2 — Features & Leak-Free Pipeline** (`notebooks/regression_family.ipynb`)
- [x] **Step 3 — Regression Family** (`notebooks/regression_family.ipynb`)
- [ ] Step 4 — Trees, Bagging & Random Forest
- [x] **Step 5 — Boosting (AdaBoost & XGBoost)** (`notebooks/boosting_adaboost_xgboost.ipynb`)
- [ ] Step 6 — ANN (Keras / PyTorch / sklearn MLP)
- [ ] Step 7 — Final Comparison Table, Model Card & Demo App

---

## 🧹 Step 1 & Data Profile
Verified inside [`notebooks/regression_family.ipynb`](notebooks/regression_family.ipynb):
- **Train shape:** `(4000, 18)` | **Test shape:** `(1500, 16)`
- **Missing values:** `avg_temp_c` has **`130`** missing rows in train and **`45`** missing rows in test
- **Target skew (`energy_mwh`):** **`5.081` (raw)** → **`0.818` (`log1p`)**
- **Class balance (`peak_overload`):** positive rate = **`0.323`** (`1292 / 4000`)

---

## 🛠️ Step 2 — Features & Leak-Free Pipeline
All preprocessing and feature engineering live inside a single scikit-learn `Pipeline` + `ColumnTransformer` fitted **strictly on training folds**:
- **Custom transformer (`PowerPulseFeatures`)**:
  - `building_age = 2026 - year_built`
  - `cooling_degrees = (avg_temp_c - 22.0).clip(lower=0)` *(preserves NaNs so median imputation happens per fold)*
  - `is_weekend` (`Saturday` / `Sunday` → `1`, `Weekday` → `0`)
  - `weekend_x_btype` (interaction between `building_type` and `is_weekend`)
  - `log_floor_area = np.log1p(floor_area_m2)`
  - `area_per_floor = floor_area_m2 / floors`
- **ColumnTransformer**:
  - Numeric (`15` features): `SimpleImputer(strategy="median")` → `StandardScaler()` *(+ optional `PolynomialFeatures(degree=2)` → `StandardScaler()`)*
  - Categorical (`6` features): `SimpleImputer(strategy="most_frequent")` → `OneHotEncoder(drop="first", handle_unknown="ignore")`
- **Leakage prevention:** `id`, `energy_mwh`, and `peak_overload` are excluded from `X`. **`energy_per_m2` (`energy_mwh / floor_area_m2`) uses the target and is intentionally kept strictly in EDA — never as a model input feature.**
- **Verification passed:** train `(3200, 43)`, val `(800, 43)`, test `(1500, 43)` with **`0` NaNs and `0` infinite values**.
- **Artifact saved by notebook:** `powerpulse_preprocessor.joblib`.

---

## 📈 Step 3A — Regression Family (`energy_mwh`, 5-Fold `KFold` CV)

All 6 model variants compared on **raw** vs **`log1p`-transformed** targets (`random_state=42`):

| Model | Target | R² (mean ± std) | RMSE (mean ± std) | MAE (mean ± std) |
|---|---|---|---|---|
| **Polynomial (deg=2) + Ridge (`alpha=0.1`)** | **`log1p`** | **`0.9167 ± 0.0216`** | **`0.7574 ± 0.1822`** | **`0.3263 ± 0.0238`** |
| Polynomial (deg=2) Plain | `log1p` | `0.9160 ± 0.0221` | `0.7607 ± 0.1842` | `0.3269 ± 0.0238` |
| Linear Regression | `log1p` | `0.8954 ± 0.0280` | `0.8493 ± 0.2114` | `0.3523 ± 0.0269` |
| Ridge | `log1p` | `0.8954 ± 0.0280` | `0.8493 ± 0.2114` | `0.3523 ± 0.0269` |
| Lasso (zeroed out `11 / 43` features) | `log1p` | `0.8926 ± 0.0289` | `0.8606 ± 0.2150` | `0.3540 ± 0.0276` |
| Elastic Net | `log1p` | `0.8923 ± 0.0284` | `0.8618 ± 0.2131` | `0.3547 ± 0.0276` |
| Polynomial (deg=2) + Ridge | `raw` | `0.7072 ± 0.0493` | `1.4031 ± 0.1810` | `0.7546 ± 0.0190` |
| Lasso | `raw` | `0.7054 ± 0.0550` | `1.4206 ± 0.2769` | `0.7850 ± 0.0253` |
| Elastic Net | `raw` | `0.7053 ± 0.0550` | `1.4207 ± 0.2771` | `0.7848 ± 0.0253` |
| Ridge | `raw` | `0.7052 ± 0.0548` | `1.4211 ± 0.2764` | `0.7873 ± 0.0252` |
| Linear Regression | `raw` | `0.7050 ± 0.0548` | `1.4213 ± 0.2761` | `0.7886 ± 0.0252` |
| Polynomial (deg=2) Plain | `raw` | `0.6988 ± 0.0605` | `1.4190 ± 0.1806` | `0.7718 ± 0.0216` |

### Raw vs `log1p` Target Comparison
![Regression Family Raw vs log1p CV R²](assets/reg_raw_vs_log1p.png)

### Out-of-Fold Residual Diagnostics (`Polynomial (deg=2) + Ridge`, `log1p`)
![Out-of-fold Residuals and Actual vs Predicted](assets/reg_residuals_oof.png)

---

## 🔍 Step 3B — Coefficients Read & Lasso Sparsity

Transforming the skewed target (`5.081` → `0.818`) boosted CV R² by **+0.19 to +0.21** across every linear model.

![Top 15 Standardized Ridge log1p Coefficients](assets/ridge_top15_coefs.png)

- **Top drivers lowering energy (vs Mall baseline):** `building_type_Warehouse` (`-0.6040`), `building_type_Residential` (`-0.4985`), `building_type_Office` (`-0.4240`), `weekend_x_btype_Office_wknd1` (`-0.2870`), `hvac_type_No HVAC` (`-0.2136`).
- **Top drivers raising energy:** `log_floor_area` (`+0.2560`), `weekend_x_btype_Hospital_wknd1` (`+0.2521`), `cooling_degrees` (`+0.1726`).
- **Lasso (`log1p`) sparsity:** zeroed out **`11 / 43`** collinear/redundant features — `num__building_age`, `num__avg_temp_c`, `num__is_weekend`, `cat__day_type_Weekday`, `cat__city_Chennai`, `cat__city_Bengaluru`, `cat__weekend_x_btype_Hotel_wknd1`, `cat__weekend_x_btype_Office_wknd0`, `cat__weekend_x_btype_Mall_wknd1`, `cat__weekend_x_btype_Residential_wknd1`, `cat__weekend_x_btype_Warehouse_wknd1`.

---

## 🎯 Step 3C — Logistic Regression (`peak_overload`, 5-Fold `StratifiedKFold` CV)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC (mean ± std) |
|---|---|---|---|---|---|
| Default (`C=1.0`) | `0.7383 ± 0.0152` | `0.6447 ± 0.0337` | `0.4210 ± 0.0343` | `0.5091 ± 0.0346` | `0.7540 ± 0.0222` |
| **Tuned (`C=0.1, class_weight='balanced'`)** | `0.6838 ± 0.0152` | `0.5076 ± 0.0172` | **`0.6858 ± 0.0329`** | **`0.5833 ± 0.0227`** | **`0.7542 ± 0.0217`** |
| Polynomial (`deg=2, C=0.1`) | `0.7348 ± 0.0194` | `0.6357 ± 0.0385` | `0.4141 ± 0.0523` | `0.5008 ± 0.0491` | `0.7423 ± 0.0217` |

### ROC Curve & Confusion Matrix (Out-of-Fold)
![Logistic Regression ROC Curve and Confusion Matrix](assets/logreg_roc_cm.png)

### Top Odds Ratios (`peak_overload`)
- **Higher overload risk:** `insulation_Poor` (`OR = 1.7723`), `cooling_degrees` (`OR = 1.6232`), `occupancy_pct` (`OR = 1.5041`), `Office_wknd0` (`OR = 1.5025`), `Hospital_wknd1` (`OR = 1.3728`), `avg_temp_c` (`OR = 1.3169`).
- **Lower overload risk:** `Office_wknd1` (`OR = 0.4071`), `hvac_type_No HVAC` (`OR = 0.5198`), `hvac_type_VRF` (`OR = 0.7169`), `insulation_Good` (`OR = 0.7499`), `solar_panels` (`OR = 0.7545`).

### Evening-Before Alert Threshold Tuning
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| `0.30` | `0.398` | `0.906` | `0.553` |
| `0.35` | `0.423` | `0.861` | `0.567` |
| **`0.40`** | `0.444` | **`0.807`** | `0.573` |
| **`0.45`** | `0.476` | `0.753` | **`0.584`** |
| `0.50` | `0.508` | `0.686` | `0.583` |
| `0.55` | `0.545` | `0.618` | `0.579` |
| `0.60` | `0.589` | `0.531` | `0.559` |

- **Recommended threshold:** **`0.45`** maximizes F1 (`0.584`, `75.3%` recall); **`0.40`** is safer when missing a contracted-demand penalty is costly (`80.7%` recall).
- **Calibration note:** `class_weight='balanced'` shifts raw probabilities upward slightly, which does not harm the ranking metric (`ROC-AUC` / Gini) and is accounted for via threshold tuning.

---

## 🏆 Estimated CV Leaderboard Score (Regression Family Only)
| Component | Metric | Weighted Score |
|---|---|---|
| `energy_mwh` (`Polynomial deg=2 + Ridge`, `log1p`) | `R² = 0.9167 ± 0.0216` | `50 × 0.9167 =` **`45.83`** |
| `peak_overload` (`LogisticRegression` tuned) | `AUC = 0.7542 ± 0.0217` (`Gini = 0.5085`) | `50 × 0.5085 =` **`25.42`** |
| **Total Estimated CV Score** | | **`71.26 / 100`** |

Beats **Baseline (`60.3`)** by **+10.96** and **Checkpoint 3 Target (`67.9`)** by **+3.36**.

---

---

## 🚀 Step 5 — Boosting: AdaBoost & XGBoost (`notebooks/boosting_adaboost_xgboost.ipynb`)

Same leak-free `PowerPulseFeatures` + `ColumnTransformer` pipeline and 5-fold CV splits (`RANDOM_STATE = 42`). **AdaBoost** tuned with `GridSearchCV`; **XGBoost** (`v3.4.1`) tuned with `RandomizedSearchCV` (`n_iter=16`) and evaluated with **per-fold early stopping** (`early_stopping_rounds=50`, preprocessor fitted inside each fold).

### Tuned Hyperparameters
- **AdaBoost Regressor (`log1p`):** `n_estimators=200, learning_rate=0.3` (depth-4 tree)
- **AdaBoost Classifier:** `n_estimators=200, learning_rate=0.1` (depth-2 tree)
- **XGBRegressor (`log1p`):** `max_depth=5, learning_rate=0.1, subsample=0.7, colsample_bytree=1.0, min_child_weight=3, reg_lambda=5.0`
- **XGBClassifier:** `max_depth=2, learning_rate=0.05, subsample=0.7, colsample_bytree=0.9, min_child_weight=3, reg_lambda=1.0`

### Regression Comparison (`energy_mwh`, 5-Fold `KFold` CV)
| Model | R² (mean ± std) | RMSE (mean ± std) | MAE (mean ± std) | Early Stop Best Iters |
|---|---|---|---|---|
| AdaBoost (tuned, `log1p`) | `0.7208 ± 0.0653` | `1.3884 ± 0.3245` | `0.7003 ± 0.0498` | N/A |
| **XGBoost (tuned + early stop, `log1p`)** | **`0.9491 ± 0.0449`** | **`0.5695 ± 0.3028`** | **`0.2043 ± 0.0223`** | avg **`809`** (`[595, 1403, 636, 785, 630]`) |

### Classification Comparison (`peak_overload`, 5-Fold `StratifiedKFold` CV)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC (mean ± std) | Early Stop Best Iters |
|---|---|---|---|---|---|---|
| AdaBoost (tuned) | `0.7348 ± 0.0165` | `0.6715 ± 0.0382` | `0.3468 ± 0.0477` | `0.4564 ± 0.0489` | `0.7457 ± 0.0200` | N/A |
| **XGBoost (tuned + early stop)** | `0.7348 ± 0.0161` | `0.6536 ± 0.0292` | `0.3761 ± 0.0593` | `0.4758 ± 0.0532` | **`0.7514 ± 0.0210`** | avg **`204`** (`[184, 255, 205, 272, 108]`) |

### Early Stopping Learning Curves (Train vs Validation)
![XGBoost Early Stopping Learning Curves](assets/xgb_early_stopping.png)

### Top 15 XGBoost Feature Importances (Both Targets)
![XGBoost Feature Importances](assets/xgb_feature_importance.png)

### Out-of-Fold ROC Curve, Confusion Matrix & Residuals
![XGBoost ROC, Confusion Matrix and Residuals](assets/xgb_roc_cm_residuals.png)

### XGBoost Evening-Before Alert Threshold Tuning
| Threshold | Precision | Recall | F1 |
|---|---|---|---|
| **`0.30`** | `0.493` | **`0.707`** | **`0.581`** |
| `0.35` | `0.534` | `0.626` | `0.576` |
| `0.40` | `0.573` | `0.551` | `0.562` |
| `0.45` | `0.618` | `0.458` | `0.526` |
| `0.50` | `0.656` | `0.376` | `0.478` |
| `0.55` | `0.710` | `0.301` | `0.423` |

### Leaderboard Progression (5-Fold CV Estimates)
| Stage | `energy_mwh` Model (R²) | `peak_overload` Model (ROC-AUC) | Estimated Score (/100) |
|---|---|---|---|
| Official Baseline | Plain Linear + Logistic | — | `60.30` |
| Checkpoint 3 Target | — | — | `67.90` |
| Step 3 (Regression Family) | Poly deg=2 + Ridge `log1p` (`0.9167`) | LogisticRegression tuned (`0.7542`) | `71.26` |
| **Step 5 (XGBoost)** | **XGBoost early stop `log1p` (`0.9491`)** | XGBoost early stop (`0.7514`) | **`72.59`** |
| **Cross-Family Blend** | **XGBoost `log1p` (`0.9491`)** | **LogisticRegression tuned (`0.7542`)** | **`72.88`** |

---

## 🔁 Reproducibility
1. Place `powerpulse_train.csv`, `powerpulse_test.csv`, and `powerpulse_sample_submission.csv` in the working folder (or `./data/`).
2. Run all cells top to bottom in [`notebooks/regression_family.ipynb`](notebooks/regression_family.ipynb) (`RANDOM_STATE = 42`).
3. Outputs generated: `powerpulse_preprocessor.joblib`, `regression_family_comparison.csv`, and `submission_regression_family.csv` (`1500` rows, `0` NaNs).
