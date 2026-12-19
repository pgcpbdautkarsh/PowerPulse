# PowerPulse Model Card

## Purpose
Predict one commercial building-day's energy use (`energy_mwh`) and peak overload probability (`peak_overload`). This is a hackathon prototype, not an operational grid-control system.

## Data
The supplied training file contains 4,000 labeled rows; the test file contains 1,500 unlabeled rows. Inputs describe building type, size, age, occupancy, date, city, weather, HVAC, insulation, lighting, solar panels, and EV chargers. `avg_temp_c` has missing values; preprocessing should impute these using training-only statistics. The overload target is 32.3% positive in training.

## Current evidence
The submitted leaderboard file scored 68.0 publicly (displayed target 67.9; baseline 60.3). On the shared 800-row validation split, the reported ANN energy R² was 0.882. A separate evaluation screenshot reported Lasso R² 0.589, RMSE 2.025 MWh, MAE 0.840 MWh and logistic ROC-AUC 0.744, F1 0.492 at threshold 0.50. These are different runs/splits and should not be presented as a single model comparison. No saved production model artifact is included yet.

## Intended use and limits
Use for demonstration and model comparison only. Predictions may be unreliable for buildings or conditions unlike the training data. Public leaderboard performance may not reflect the hidden test half. Do not use predictions as the sole basis for demand penalties, grid dispatch, or customer decisions.

## Fairness and review
The dataset includes city and building type, which may act as proxies for regional or socioeconomic differences. Review subgroup error and overload rates before any real deployment. The dataset does not provide demographic attributes, so a full fairness assessment is not possible from these files alone.

## Reproducibility
Train the selected regression and classification pipelines on the supplied training data, save them as `energy_model.joblib` and `overload_model.joblib`, and keep preprocessing inside each pipeline. Record the exact split, random seeds, package versions, model parameters, and validation metrics alongside those artifacts.
