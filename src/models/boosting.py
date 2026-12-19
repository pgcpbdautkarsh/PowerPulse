
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score, KFold, StratifiedKFold
from sklearn.ensemble import (
    AdaBoostRegressor, AdaBoostClassifier,
    GradientBoostingRegressor, GradientBoostingClassifier
)
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
from xgboost import XGBRegressor, XGBClassifier

from src.features.preprocessing import build_preprocessor, prepare_features

warnings.filterwarnings("ignore")

os.makedirs("artifacts/regression", exist_ok=True)
os.makedirs("artifacts/classification", exist_ok=True)
os.makedirs("reports", exist_ok=True)

df = pd.read_csv("data/raw/powerpulse_train.csv")

X = prepare_features(df)
y_reg = df["energy_mwh"]
y_clf = df["peak_overload"]

X_train_r, X_val_r, y_train_r, y_val_r = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

X_train_c, X_val_c, y_train_c, y_val_c = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf
)

reg_cv = KFold(n_splits=5, shuffle=True, random_state=42)
clf_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

results = []

# --------------------------------------------------
# 1. AdaBoost and Gradient Boosting - Regression
# --------------------------------------------------

reg_models = {
    "AdaBoost": AdaBoostRegressor(
        estimator=DecisionTreeRegressor(max_depth=4),
        n_estimators=150,
        learning_rate=0.05,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
}

for name, model in reg_models.items():
    print(f"\nTraining regression: {name}")

    full_model = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model)
    ])

    full_model.fit(X_train_r, y_train_r)
    predictions = full_model.predict(X_val_r)

    cv_scores = cross_val_score(
        full_model, X, y_reg, cv=reg_cv,
        scoring="r2", n_jobs=-1
    )

    results.append({
        "Model": name,
        "Target": "energy_mwh",
        "R2": r2_score(y_val_r, predictions),
        "MAE": mean_absolute_error(y_val_r, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_val_r, predictions)),
        "CV_R2_Mean": cv_scores.mean(),
        "CV_R2_Std": cv_scores.std()
    })

    joblib.dump(
        full_model,
        f"artifacts/regression/{name.lower()}_boosting.joblib"
    )

# --------------------------------------------------
# 2. XGBoost Regression - Early Stopping
# --------------------------------------------------

print("\nTraining XGBoost Regression with Early Stopping...")

X_fit, X_es, y_fit, y_es = train_test_split(
    X_train_r, y_train_r, test_size=0.15, random_state=42
)

reg_preprocessor = build_preprocessor()

X_fit_p = reg_preprocessor.fit_transform(X_fit, y_fit)
X_es_p = reg_preprocessor.transform(X_es)
X_val_p = reg_preprocessor.transform(X_val_r)

xgb_reg = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="reg:squarederror",
    eval_metric="rmse",
    early_stopping_rounds=30,
    random_state=42,
    n_jobs=-1
)

xgb_reg.fit(
    X_fit_p, y_fit,
    eval_set=[(X_es_p, y_es)],
    verbose=False
)

reg_predictions = xgb_reg.predict(X_val_p)

results.append({
    "Model": "XGBoost_EarlyStopping",
    "Target": "energy_mwh",
    "R2": r2_score(y_val_r, reg_predictions),
    "MAE": mean_absolute_error(y_val_r, reg_predictions),
    "RMSE": np.sqrt(mean_squared_error(y_val_r, reg_predictions)),
    "Best_Iteration": xgb_reg.best_iteration
})

joblib.dump(
    Pipeline([("preprocess", reg_preprocessor), ("model", xgb_reg)]),
    "artifacts/regression/xgboost_earlystopping.joblib"
)

print("Regression best iteration:", xgb_reg.best_iteration)

# --------------------------------------------------
# 3. AdaBoost and Gradient Boosting - Classification
# --------------------------------------------------

clf_models = {
    "AdaBoost": AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=2),
        n_estimators=150,
        learning_rate=0.05,
        random_state=42
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
}

for name, model in clf_models.items():
    print(f"\nTraining classification: {name}")

    full_model = Pipeline([
        ("preprocess", build_preprocessor()),
        ("model", model)
    ])

    full_model.fit(X_train_c, y_train_c)

    predictions = full_model.predict(X_val_c)
    probabilities = full_model.predict_proba(X_val_c)[:, 1]

    cv_scores = cross_val_score(
        full_model, X, y_clf, cv=clf_cv,
        scoring="roc_auc", n_jobs=-1
    )

    results.append({
        "Model": name,
        "Target": "peak_overload",
        "Accuracy": accuracy_score(y_val_c, predictions),
        "Precision": precision_score(y_val_c, predictions, zero_division=0),
        "Recall": recall_score(y_val_c, predictions, zero_division=0),
        "F1": f1_score(y_val_c, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_val_c, probabilities),
        "CV_ROC_AUC_Mean": cv_scores.mean(),
        "CV_ROC_AUC_Std": cv_scores.std()
    })

    joblib.dump(
        full_model,
        f"artifacts/classification/{name.lower()}_boosting.joblib"
    )

# --------------------------------------------------
# 4. XGBoost Classification - Early Stopping
# --------------------------------------------------

print("\nTraining XGBoost Classification with Early Stopping...")

X_fit, X_es, y_fit, y_es = train_test_split(
    X_train_c, y_train_c,
    test_size=0.15,
    random_state=42,
    stratify=y_train_c
)

clf_preprocessor = build_preprocessor()

X_fit_p = clf_preprocessor.fit_transform(X_fit, y_fit)
X_es_p = clf_preprocessor.transform(X_es)
X_val_p = clf_preprocessor.transform(X_val_c)

positive = (y_fit == 1).sum()
negative = (y_fit == 0).sum()

xgb_clf = XGBClassifier(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=4,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="auc",
    early_stopping_rounds=30,
    scale_pos_weight=negative / positive,
    random_state=42,
    n_jobs=-1
)

xgb_clf.fit(
    X_fit_p, y_fit,
    eval_set=[(X_es_p, y_es)],
    verbose=False
)

clf_predictions = xgb_clf.predict(X_val_p)
clf_probabilities = xgb_clf.predict_proba(X_val_p)[:, 1]

results.append({
    "Model": "XGBoost_EarlyStopping",
    "Target": "peak_overload",
    "Accuracy": accuracy_score(y_val_c, clf_predictions),
    "Precision": precision_score(y_val_c, clf_predictions, zero_division=0),
    "Recall": recall_score(y_val_c, clf_predictions, zero_division=0),
    "F1": f1_score(y_val_c, clf_predictions, zero_division=0),
    "ROC_AUC": roc_auc_score(y_val_c, clf_probabilities),
    "Best_Iteration": xgb_clf.best_iteration
})

joblib.dump(
    Pipeline([("preprocess", clf_preprocessor), ("model", xgb_clf)]),
    "artifacts/classification/xgboost_earlystopping.joblib"
)

print("Classification best iteration:", xgb_clf.best_iteration)

# --------------------------------------------------
# 5. Save results
# --------------------------------------------------

results_df = pd.DataFrame(results)
results_df.to_csv("reports/boosting_results.csv", index=False)

print("\n========== BOOSTING RESULTS ==========")
print(results_df.to_string(index=False))

print("\nBoosting experiments with XGBoost early stopping completed!")
