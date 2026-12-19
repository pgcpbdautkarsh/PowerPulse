from pathlib import Path
import pandas as pd
import joblib

from src.features.preprocessing import prepare_features

ROOT = Path(__file__).resolve().parents[2]

train_path = ROOT / "data/raw/powerpulse_train.csv"
test_path = ROOT / "data/raw/powerpulse_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_test = prepare_features(test_df)

model_path = ROOT / "artifacts/regression/decisiontree.joblib"
model = joblib.load(model_path)

predictions = model.predict(X_test)

submission = pd.DataFrame({
    "id": test_df["id"],
    "energy_mwh": predictions
})

output_dir = ROOT / "submissions"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "decision_tree_regression_submission.csv"
submission.to_csv(output_path, index=False)

print("Decision Tree submission generated!")
print("Shape:", submission.shape)
print("Missing values:", submission.isnull().sum().sum())
print(submission.head())
print("Saved at:", output_path)