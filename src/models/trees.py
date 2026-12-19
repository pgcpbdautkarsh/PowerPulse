import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier, plot_tree
from sklearn.ensemble import (
    BaggingRegressor, BaggingClassifier,
    RandomForestRegressor, RandomForestClassifier
)
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.features.preprocessing import build_preprocessor, prepare_features

os.makedirs("artifacts/regression", exist_ok=True)
os.makedirs("artifacts/classification", exist_ok=True)
os.makedirs("reports/figures", exist_ok=True)

df = pd.read_csv("data/raw/powerpulse_train.csv")
X = prepare_features(df)
yr = df["energy_mwh"]
yc = df["peak_overload"]

Xr_train, Xr_val, yr_train, yr_val = train_test_split(
    X, yr, test_size=0.2, random_state=42
)

Xc_train, Xc_val, yc_train, yc_val = train_test_split(
    X, yc, test_size=0.2, random_state=42, stratify=yc
)

reg_cv = KFold(n_splits=5, shuffle=True, random_state=42)
clf_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

reg_models = {}
clf_models = {}
results = []

# DEPTH TUNING
print("Tuning decision tree depth...")

depth_scores = {}

for depth in [3, 5, 7, 10, 15, None]:
    pipe = Pipeline([
        ("prep", build_preprocessor()),
        ("model", DecisionTreeRegressor(
            max_depth=depth, random_state=42
        ))
    ])

    scores = cross_val_score(
        pipe, Xr_train, yr_train, cv=reg_cv,
        scoring="r2", n_jobs=-1
    )
    depth_scores[depth] = scores.mean()

best_depth = max(depth_scores, key=depth_scores.get)
print("Best regression tree depth:", best_depth)

for depth, score in depth_scores.items():
    print(depth, round(score, 4))

# REGRESSION MODELS
reg_models["DecisionTree"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", DecisionTreeRegressor(
        max_depth=best_depth, random_state=42
    ))
])

reg_models["Bagging"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", BaggingRegressor(
        estimator=DecisionTreeRegressor(max_depth=10),
        n_estimators=100,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ))
])

reg_models["RandomForest"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ))
])

for name, model in reg_models.items():
    print("\nTraining regression:", name)
    cv_scores = cross_val_score(
        model, Xr_train, yr_train,
        cv=reg_cv, scoring="r2", n_jobs=-1
    )

    model.fit(Xr_train, yr_train)
    pred = model.predict(Xr_val)

    results.append({
        "Model": name,
        "Target": "energy_mwh",
        "R2": r2_score(yr_val, pred),
        "MAE": mean_absolute_error(yr_val, pred),
        "RMSE": np.sqrt(mean_squared_error(yr_val, pred)),
        "CV_R2_Mean": cv_scores.mean(),
        "CV_R2_Std": cv_scores.std(),
        "OOB_Score": getattr(model.named_steps["model"], "oob_score_", np.nan)
    })

    joblib.dump(model, f"artifacts/regression/{name.lower()}.joblib")

# CLASSIFICATION MODELS
clf_models["DecisionTree"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", DecisionTreeClassifier(
        max_depth=7, class_weight="balanced", random_state=42
    ))
])

clf_models["Bagging"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", BaggingClassifier(
        estimator=DecisionTreeClassifier(max_depth=10),
        n_estimators=100,
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ))
])

clf_models["RandomForest"] = Pipeline([
    ("prep", build_preprocessor()),
    ("model", RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1
    ))
])

for name, model in clf_models.items():
    print("\nTraining classification:", name)

    cv_scores = cross_val_score(
        model, Xc_train, yc_train,
        cv=clf_cv, scoring="roc_auc", n_jobs=-1
    )

    model.fit(Xc_train, yc_train)

    prob = model.predict_proba(Xc_val)[:, 1]
    pred = (prob >= 0.5).astype(int)

    results.append({
        "Model": name,
        "Target": "peak_overload",
        "Accuracy": accuracy_score(yc_val, pred),
        "Precision": precision_score(yc_val, pred, zero_division=0),
        "Recall": recall_score(yc_val, pred, zero_division=0),
        "F1": f1_score(yc_val, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(yc_val, prob),
        "CV_ROC_AUC_Mean": cv_scores.mean(),
        "CV_ROC_AUC_Std": cv_scores.std(),
        "OOB_Score": getattr(model.named_steps["model"], "oob_score_", np.nan)
    })

    joblib.dump(model, f"artifacts/classification/{name.lower()}.joblib")

# PLOT TREE
tree_model = reg_models["DecisionTree"]
feature_names = tree_model.named_steps["prep"].named_steps[
    "preprocessor"
].get_feature_names_out()

plt.figure(figsize=(24, 12))
plot_tree(
    tree_model.named_steps["model"],
    feature_names=feature_names,
    filled=True,
    max_depth=3,
    fontsize=7
)
plt.savefig("reports/figures/decision_tree.png", bbox_inches="tight")
plt.close()

# FEATURE IMPORTANCE
rf = reg_models["RandomForest"].named_steps["model"]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf.feature_importances_
}).sort_values("Importance", ascending=False)

importance.to_csv("reports/regression_feature_importance.csv", index=False)

result_df = pd.DataFrame(results)
result_df.to_csv("reports/tree_ensemble_results.csv", index=False)

print("\n========== TREE & ENSEMBLE RESULTS ==========")
print(result_df.to_string(index=False))
print("\nBest tree depth:", best_depth)
print("\nTop 15 regression features:")
print(importance.head(15).to_string(index=False))
print("\nTree experiments completed!")
