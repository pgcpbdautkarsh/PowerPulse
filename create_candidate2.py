import joblib
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.base import clone

ROOT = Path(__file__).resolve().parent

# Load datasets
train = pd.read_csv(ROOT / "data/raw/powerpulse_train.csv")
test = pd.read_csv(ROOT / "data/raw/powerpulse_test.csv")

# Separate features and targets
X_train = train.drop(
    columns=["id", "energy_mwh", "peak_overload"]
)

y_energy = train["energy_mwh"]
y_overload = train["peak_overload"].astype(int)

X_test = test.drop(columns=["id"])

# Load existing model configurations
ann_saved = joblib.load(
    ROOT / "artifacts/regression/final_ann_regression.joblib"
)

gb_saved = joblib.load(
    ROOT / "artifacts/classification/gradientboosting_boosting.joblib"
)

# Create fresh models without modifying original artifacts
ann = clone(ann_saved)
gb = clone(gb_saved)

print("Training ANN on complete training data...")
ann.fit(X_train, y_energy)

print("Training Gradient Boosting on complete training data...")
gb.fit(X_train, y_overload)

# Generate predictions
energy_predictions = ann.predict(X_test)
overload_probabilities = gb.predict_proba(X_test)[:, 1]

# Create candidate submission
submission = pd.DataFrame({
    "id": test["id"],
    "energy_mwh": energy_predictions,
    "peak_overload": overload_probabilities
})

# Validation checks
assert len(submission) == len(test)
assert list(submission.columns) == [
    "id", "energy_mwh", "peak_overload"
]
assert not submission.isna().any().any()
assert np.isfinite(submission["energy_mwh"]).all()
assert submission["peak_overload"].between(0, 1).all()

# Save separately; preserve previous submissions
output_dir = ROOT / "submissions"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "powerpulse_candidate2.csv"
submission.to_csv(output_path, index=False)

print("\nCandidate 2 generated successfully!")
print("File:", output_path)
print("Shape:", submission.shape)
print("\nFirst five predictions:")
print(submission.head().to_string(index=False))

print("\nPrediction summary:")
print(submission[["energy_mwh", "peak_overload"]].describe())

print("\nOriginal models have not been overwritten.")
