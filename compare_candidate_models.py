import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    roc_auc_score, f1_score, accuracy_score,
    precision_score, recall_score
)

ROOT = Path(__file__).resolve().parent

train = pd.read_csv(ROOT / "data/raw/powerpulse_train.csv")

X = train.drop(columns=["id", "energy_mwh", "peak_overload"])
y_energy = train["energy_mwh"]
y_overload = train["peak_overload"].astype(int)

X_train, X_valid, ye_train, ye_valid, yo_train, yo_valid = train_test_split(
    X, y_energy, y_overload,
    test_size=0.2,
    random_state=42,
    stratify=y_overload
)

# Load existing model pipelines
ann = joblib.load(ROOT / "artifacts/regression/final_ann_regression.joblib")
poly = joblib.load(ROOT / "artifacts/regression/best_regression.joblib")
gb = joblib.load(ROOT / "artifacts/classification/gradientboosting_boosting.joblib")
xgb = joblib.load(ROOT / "artifacts/classification/xgboost_earlystopping.joblib")

# Fresh copies: no fitted state from the saved full-data models
models = {
    "ANN": clone(ann),
    "Polynomial": clone(poly),
    "Random Forest": Pipeline([
        ("preprocess", clone(ann.named_steps["preprocess"])),
        ("model", RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ))
    ])
}

regression_results = []

for name, model in models.items():
    print(f"\nTraining regression: {name}")
    model.fit(X_train, ye_train)
    pred = model.predict(X_valid)

    regression_results.append({
        "Model": name,
        "R2": r2_score(ye_valid, pred),
        "MAE": mean_absolute_error(ye_valid, pred),
        "RMSE": np.sqrt(mean_squared_error(ye_valid, pred))
    })

# Classification models
classifiers = {
    "Random Forest": Pipeline([
        ("preprocess", clone(gb.named_steps["preprocess"])),
        ("model", RandomForestClassifier(
            n_estimators=200,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ))
    ]),
    "Gradient Boosting": clone(gb),
    "XGBoost": clone(xgb)
}

classification_results = []

for name, model in classifiers.items():
    print(f"\nTraining classification: {name}")

    # Disable early stopping for this first common-split comparison.
    # This keeps the existing XGBoost estimator configuration otherwise intact.
    if name == "XGBoost":
        model.set_params(model__early_stopping_rounds=None)

    model.fit(X_train, yo_train)
    probabilities = model.predict_proba(X_valid)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    classification_results.append({
        "Model": name,
        "ROC_AUC": roc_auc_score(yo_valid, probabilities),
        "F1": f1_score(yo_valid, predictions),
        "Accuracy": accuracy_score(yo_valid, predictions),
        "Precision": precision_score(yo_valid, predictions, zero_division=0),
        "Recall": recall_score(yo_valid, predictions, zero_division=0)
    })

regression_df = pd.DataFrame(regression_results).sort_values(
    "R2", ascending=False
)
classification_df = pd.DataFrame(classification_results).sort_values(
    "ROC_AUC", ascending=False
)

print("\n" + "=" * 65)
print("REGRESSION RESULTS")
print(regression_df.round(4).to_string(index=False))

print("\n" + "=" * 65)
print("CLASSIFICATION RESULTS")
print(classification_df.round(4).to_string(index=False))

regression_df.to_csv(ROOT / "reports/candidate_regression_results.csv", index=False)
classification_df.to_csv(ROOT / "reports/candidate_classification_results.csv", index=False)

print("\nSaved comparison reports in reports/")
