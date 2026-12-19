import os
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, KFold, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import (
    LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from src.features.preprocessing import build_preprocessor, prepare_features

os.makedirs("artifacts/regression", exist_ok=True)
os.makedirs("artifacts/classification", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# 1. Load data
df = pd.read_csv("data/raw/powerpulse_train.csv")
X = prepare_features(df)
y_reg = df["energy_mwh"]
y_clf = df["peak_overload"]

# 2. Identical reproducible validation split
X_train, X_val, yr_train, yr_val = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)

_, _, yc_train, yc_val = train_test_split(
    X, y_clf, test_size=0.2, random_state=42,
    stratify=y_clf
)

# 3. Regression models
def make_pipeline(model, polynomial=False):
    steps = [("preprocess", build_preprocessor())]

    if polynomial:
        steps.append(
            ("polynomial", PolynomialFeatures(degree=2, include_bias=False))
        )

    steps.append(("model", model))
    return Pipeline(steps)


models = {
    "Linear": make_pipeline(LinearRegression()),

    "Polynomial": make_pipeline(
        LinearRegression(), polynomial=True
    ),

    "Ridge": make_pipeline(Ridge(alpha=10.0)),

    "Lasso": make_pipeline(Lasso(alpha=0.01, max_iter=10000)),

    "ElasticNet": make_pipeline(
        ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=10000)
    ),

    "Linear_LogTarget": TransformedTargetRegressor(
        regressor=make_pipeline(LinearRegression()),
        func=np.log1p,
        inverse_func=np.expm1
    ),

    "Ridge_LogTarget": TransformedTargetRegressor(
        regressor=make_pipeline(Ridge(alpha=10.0)),
        func=np.log1p,
        inverse_func=np.expm1
    )
}

reg_results = []
fitted_reg = {}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, model in models.items():
    print(f"\nTraining regression: {name}")

    scores = cross_validate(
        model, X_train, yr_train,
        cv=cv,
        scoring={
            "r2": "r2",
            "mae": "neg_mean_absolute_error",
            "rmse": "neg_root_mean_squared_error"
        },
        n_jobs=-1
    )

    model.fit(X_train, yr_train)
    pred = model.predict(X_val)

    reg_results.append({
        "Model": name,
        "Validation_R2": r2_score(yr_val, pred),
        "Validation_MAE": mean_absolute_error(yr_val, pred),
        "Validation_RMSE": np.sqrt(mean_squared_error(yr_val, pred)),
        "CV_R2_Mean": scores["test_r2"].mean(),
        "CV_R2_Std": scores["test_r2"].std(),
        "CV_MAE_Mean": -scores["test_mae"].mean(),
        "CV_RMSE_Mean": -scores["test_rmse"].mean()
    })

    fitted_reg[name] = model

reg_table = pd.DataFrame(reg_results).sort_values(
    "Validation_R2", ascending=False
)

print("\n========== REGRESSION RESULTS ==========")
print(reg_table.to_string(index=False))

reg_table.to_csv("reports/regression_results.csv", index=False)

best_reg_name = reg_table.iloc[0]["Model"]
best_reg = fitted_reg[best_reg_name]

joblib.dump(best_reg, "artifacts/regression/best_regression.joblib")

print("\nBest regression model:", best_reg_name)

# 4. Read linear regression coefficients
linear_model = fitted_reg["Linear"]
feature_names = (
    linear_model
    .named_steps["preprocess"]
    .named_steps["preprocessor"]
    .get_feature_names_out()
)

coefficients = linear_model.named_steps["model"].coef_

coef_table = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": coefficients
})

coef_table["Absolute_Coefficient"] = coef_table["Coefficient"].abs()
coef_table = coef_table.sort_values(
    "Absolute_Coefficient", ascending=False
)

print("\nTop 15 linear regression coefficients:")
print(coef_table.head(15).to_string(index=False))

coef_table.to_csv("reports/linear_coefficients.csv", index=False)

# 5. Logistic Regression
print("\nTraining Logistic Regression...")

Xc_train, Xc_val, yc_train, yc_val = train_test_split(
    X, y_clf, test_size=0.2, random_state=42,
    stratify=y_clf
)

logistic = make_pipeline(
    LogisticRegression(
        max_iter=2000,
        class_weight=None
    )
)

clf_cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)

clf_scores = cross_validate(
    logistic, Xc_train, yc_train,
    cv=clf_cv,
    scoring={
        "accuracy": "accuracy",
        "f1": "f1",
        "roc_auc": "roc_auc"
    },
    n_jobs=-1
)

logistic.fit(Xc_train, yc_train)

probabilities = logistic.predict_proba(Xc_val)[:, 1]
predictions = (probabilities >= 0.5).astype(int)

clf_results = {
    "Model": "Logistic Regression",
    "Accuracy": accuracy_score(yc_val, predictions),
    "Precision": precision_score(yc_val, predictions, zero_division=0),
    "Recall": recall_score(yc_val, predictions, zero_division=0),
    "F1": f1_score(yc_val, predictions, zero_division=0),
    "ROC_AUC": roc_auc_score(yc_val, probabilities),
    "CV_Accuracy_Mean": clf_scores["test_accuracy"].mean(),
    "CV_Accuracy_Std": clf_scores["test_accuracy"].std(),
    "CV_F1_Mean": clf_scores["test_f1"].mean(),
    "CV_ROC_AUC_Mean": clf_scores["test_roc_auc"].mean()
}

print("\n========== CLASSIFICATION RESULTS ==========")
print(pd.Series(clf_results).to_string())

pd.DataFrame([clf_results]).to_csv(
    "reports/logistic_results.csv", index=False
)

joblib.dump(
    logistic,
    "artifacts/classification/logistic_regression.joblib"
)

print("\nRegression and Logistic experiments completed!")
