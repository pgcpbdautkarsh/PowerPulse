from pathlib import Path
import pandas as pd
import joblib

from src.features.preprocessing import build_preprocessor, prepare_features
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]

train_path = ROOT / "data/raw/powerpulse_train.csv"
test_path = ROOT / "data/raw/powerpulse_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

X_train = prepare_features(train_df)
y_train = train_df["energy_mwh"]

X_test = prepare_features(test_df)

model = Pipeline([
    ("preprocess", build_preprocessor()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=42
    ))
])

print("Training regression model on all training rows...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

submission = pd.DataFrame({
    "id": test_df["id"],
    "energy_mwh": predictions
})

output_dir = ROOT / "submissions"
output_dir.mkdir(exist_ok=True)

output_path = output_dir / "powerpulse_regression_submission.csv"
submission.to_csv(output_path, index=False)

joblib.dump(model, ROOT / "artifacts/regression/final_ann_regression.joblib")

print("\nSubmission generated:", output_path)
print("Shape:", submission.shape)
print("Missing values:", submission.isnull().sum().sum())
print(submission.head())