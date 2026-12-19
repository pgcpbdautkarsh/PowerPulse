import pandas as pd

from sklearn.model_selection import train_test_split
from src.features.preprocessing import (
    build_preprocessor,
    prepare_features
)

train = pd.read_csv("data/raw/powerpulse_train.csv")

X = prepare_features(train)
y = train["energy_mwh"]

X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocessor = build_preprocessor()

X_train_processed = preprocessor.fit_transform(X_train)
X_val_processed = preprocessor.transform(X_val)

print("Training shape:", X_train_processed.shape)
print("Validation shape:", X_val_processed.shape)
print("Missing values handled:", not pd.isna(X_train_processed).any())
print("Pipeline test successful!")
