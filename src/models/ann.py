
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from src.features.preprocessing import build_preprocessor, prepare_features

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. Setup
# --------------------------------------------------

os.makedirs("artifacts/regression", exist_ok=True)
os.makedirs("artifacts/classification", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

df = pd.read_csv("data/raw/powerpulse_train.csv")

X = prepare_features(df)
y_reg = df["energy_mwh"]
y_clf = df["peak_overload"]

X_train_r, X_val_r, y_train_r, y_val_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

X_train_c, X_val_c, y_train_c, y_val_c = train_test_split(
    X, y_clf, test_size=0.2,
    random_state=42, stratify=y_clf
)

results = []

# --------------------------------------------------
# 2. ANN Regression
# --------------------------------------------------

print("\nTraining ANN Regression...")

ann_reg = Pipeline([
    ("preprocess", build_preprocessor()),
    ("model", MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=0.001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=42
    ))
])

ann_reg.fit(X_train_r, y_train_r)

reg_predictions = ann_reg.predict(X_val_r)
reg_model = ann_reg.named_steps["model"]

results.append({
    "Model": "ANN",
    "Target": "energy_mwh",
    "R2": r2_score(y_val_r, reg_predictions),
    "MAE": mean_absolute_error(y_val_r, reg_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_val_r, reg_predictions)),
    "Epochs": reg_model.n_iter_
})

joblib.dump(
    ann_reg,
    "artifacts/regression/ann_regression.joblib"
)

# Regression training loss curve
plt.figure(figsize=(8, 5))
plt.plot(reg_model.loss_curve_, label="Training loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("ANN Regression - Training Loss")
plt.legend()
plt.tight_layout()
plt.savefig("reports/figures/ann_regression_loss.png")
plt.close()

# --------------------------------------------------
# 3. ANN Classification
# --------------------------------------------------

print("\nTraining ANN Classification...")

ann_clf = Pipeline([
    ("preprocess", build_preprocessor()),
    ("model", MLPClassifier(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        alpha=0.001,
        batch_size=64,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=42
    ))
])

ann_clf.fit(X_train_c, y_train_c)

clf_predictions = ann_clf.predict(X_val_c)
clf_probabilities = ann_clf.predict_proba(X_val_c)[:, 1]

clf_model = ann_clf.named_steps["model"]

results.append({
    "Model": "ANN",
    "Target": "peak_overload",
    "Accuracy": accuracy_score(y_val_c, clf_predictions),
    "Precision": precision_score(y_val_c, clf_predictions, zero_division=0),
    "Recall": recall_score(y_val_c, clf_predictions, zero_division=0),
    "F1": f1_score(y_val_c, clf_predictions, zero_division=0),
    "ROC_AUC": roc_auc_score(y_val_c, clf_probabilities),
    "Epochs": clf_model.n_iter_
})

joblib.dump(
    ann_clf,
    "artifacts/classification/ann_classification.joblib"
)

# Classification loss curve
plt.figure(figsize=(8, 5))
plt.plot(clf_model.loss_curve_, label="Training loss")
plt.xlabel("Iterations")
plt.ylabel("Loss")
plt.title("ANN Classification - Training Loss")
plt.legend()
plt.tight_layout()
plt.savefig("reports/figures/ann_classification_loss.png")
plt.close()

# Classification validation score curve
if clf_model.validation_scores_ is not None:
    plt.figure(figsize=(8, 5))
    plt.plot(clf_model.validation_scores_, label="Validation accuracy")
    plt.xlabel("Iterations")
    plt.ylabel("Accuracy")
    plt.title("ANN Classification - Validation Score")
    plt.legend()
    plt.tight_layout()
    plt.savefig("reports/figures/ann_classification_validation.png")
    plt.close()

# --------------------------------------------------
# 4. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df.to_csv("reports/ann_results.csv", index=False)

print("\n========== ANN RESULTS ==========")
print(results_df.to_string(index=False))

print("\nANN experiments completed successfully!")
