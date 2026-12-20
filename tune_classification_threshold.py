import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.base import clone
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score,
    roc_auc_score, accuracy_score
)

ROOT = Path(__file__).resolve().parent

df = pd.read_csv(ROOT / "data/raw/powerpulse_train.csv")

X = df.drop(columns=["id", "energy_mwh", "peak_overload"])
y = df["peak_overload"].astype(int)

X_train, X_valid, y_train, y_valid = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

gb_saved = joblib.load(
    ROOT / "artifacts/classification/gradientboosting_boosting.joblib"
)

rf = Pipeline([
    ("preprocess", clone(gb_saved.named_steps["preprocess"])),
    ("model", RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ))
])

gb = clone(gb_saved)

models = {
    "Random Forest": rf,
    "Gradient Boosting": gb
}

results = []

for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)

    probabilities = model.predict_proba(X_valid)[:, 1]
    auc = roc_auc_score(y_valid, probabilities)

    for threshold in np.arange(0.20, 0.81, 0.025):
        predictions = (probabilities >= threshold).astype(int)

        results.append({
            "Model": name,
            "Threshold": round(threshold, 3),
            "ROC_AUC": auc,
            "F1": f1_score(y_valid, predictions),
            "Precision": precision_score(
                y_valid, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_valid, predictions, zero_division=0
            ),
            "Accuracy": accuracy_score(y_valid, predictions)
        })

results = pd.DataFrame(results)

for name in models:
    subset = results[results["Model"] == name]
    best = subset.loc[subset["F1"].idxmax()]

    print(f"\n{'='*50}")
    print("BEST F1:", name)
    print(best.to_string())

    print("\nTop 5 thresholds:")
    print(
        subset.sort_values("F1", ascending=False)
        .head(5).round(4).to_string(index=False)
    )

results.to_csv(
    ROOT / "reports/classification_threshold_results.csv",
    index=False
)

print("\nSaved: reports/classification_threshold_results.csv")
