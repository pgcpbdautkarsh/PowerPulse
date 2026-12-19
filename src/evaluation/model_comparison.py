
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

from src.features.preprocessing import prepare_features

os.makedirs("reports/figures", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# --------------------------------------------------
# 1. Load data and reproduce validation splits
# --------------------------------------------------

df = pd.read_csv("data/raw/powerpulse_train.csv")

X = prepare_features(df)
y_reg = df["energy_mwh"]
y_clf = df["peak_overload"]

X_train_r, X_val_r, yr_train, yr_val = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

X_train_c, X_val_c, yc_train, yc_val = train_test_split(
    X, y_clf, test_size=0.2,
    random_state=42, stratify=y_clf
)

# --------------------------------------------------
# 2. Load trained regression models
# --------------------------------------------------

regression_models = {
    "ANN": "artifacts/regression/ann_regression.joblib",
    "Polynomial": "artifacts/regression/best_regression.joblib",
    "Random Forest": "artifacts/regression/randomforest.joblib",
    "XGBoost Early Stopping": "artifacts/regression/xgboost_earlystopping.joblib"
}

reg_results = []
reg_predictions = {}

for name, path in regression_models.items():

    if not os.path.exists(path):
        print("Missing regression model:", path)
        continue

    model = joblib.load(path)
    predictions = model.predict(X_val_r)

    reg_predictions[name] = predictions

    reg_results.append({
        "Model": name,
        "R2": r2_score(yr_val, predictions),
        "MAE": mean_absolute_error(yr_val, predictions),
        "RMSE": np.sqrt(mean_squared_error(yr_val, predictions))
    })

reg_table = pd.DataFrame(reg_results).sort_values(
    "R2", ascending=False
)

print("\n========== FINAL REGRESSION COMPARISON ==========")
print(reg_table.to_string(index=False))

reg_table.to_csv(
    "reports/final_regression_comparison.csv", index=False
)

# --------------------------------------------------
# 3. Regression residual plots
# --------------------------------------------------

for name, predictions in reg_predictions.items():

    residuals = yr_val - predictions

    plt.figure(figsize=(8, 5))
    plt.scatter(predictions, residuals, alpha=0.6)
    plt.axhline(0, linestyle="--")
    plt.xlabel("Predicted Energy (MWh)")
    plt.ylabel("Residual")
    plt.title(f"Residual Plot - {name}")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"reports/figures/residual_{filename}.png"
    )
    plt.close()

# --------------------------------------------------
# 4. Load classification models
# --------------------------------------------------

classification_models = {
    "Logistic Regression":
        "artifacts/classification/logistic_regression.joblib",

    "Random Forest":
        "artifacts/classification/randomforest.joblib",

    "Gradient Boosting":
        "artifacts/classification/gradientboosting_boosting.joblib",

    "XGBoost Early Stopping":
        "artifacts/classification/xgboost_earlystopping.joblib",

    "ANN":
        "artifacts/classification/ann_classification.joblib"
}

clf_results = []
clf_probabilities = {}

for name, path in classification_models.items():

    if not os.path.exists(path):
        print("Missing classification model:", path)
        continue

    model = joblib.load(path)

    predictions = model.predict(X_val_c)
    probabilities = model.predict_proba(X_val_c)[:, 1]

    clf_probabilities[name] = probabilities

    clf_results.append({
        "Model": name,
        "Accuracy": accuracy_score(yc_val, predictions),
        "Precision": precision_score(
            yc_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            yc_val, predictions, zero_division=0
        ),
        "F1": f1_score(
            yc_val, predictions, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(yc_val, probabilities)
    })

    # Confusion matrix
    cm = confusion_matrix(yc_val, predictions)

    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["No Overload", "Overload"],
        yticklabels=["No Overload", "Overload"]
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")
    plt.savefig(
        f"reports/figures/confusion_{filename}.png"
    )
    plt.close()

clf_table = pd.DataFrame(clf_results).sort_values(
    "ROC_AUC", ascending=False
)

print("\n========== FINAL CLASSIFICATION COMPARISON ==========")
print(clf_table.to_string(index=False))

clf_table.to_csv(
    "reports/final_classification_comparison.csv",
    index=False
)

# --------------------------------------------------
# 5. Combined ROC curve
# --------------------------------------------------

plt.figure(figsize=(9, 7))

for name, probabilities in clf_probabilities.items():

    fpr, tpr, _ = roc_curve(yc_val, probabilities)
    auc = roc_auc_score(yc_val, probabilities)

    plt.plot(
        fpr, tpr,
        label=f"{name} (AUC = {auc:.3f})"
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison - Classification Models")
plt.legend()
plt.tight_layout()

plt.savefig("reports/figures/combined_roc_curve.png")
plt.close()

# --------------------------------------------------
# 6. Final summary
# --------------------------------------------------

print("\n========== BEST MODELS ==========")

if not reg_table.empty:
    print("Best regression:", reg_table.iloc[0]["Model"])

if not clf_table.empty:
    print("Best classification by ROC-AUC:",
          clf_table.iloc[0]["Model"])

print("\nEvaluation complete!")
print("Results saved in reports/")
print("Plots saved in reports/figures/")
