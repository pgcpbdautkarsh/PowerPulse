import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class BuildingFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Building age
        X["building_age_years"] = 2026 - X["year_built"]

        # Cooling demand above 22 degrees
        X["cooling_degrees"] = (
            X["avg_temp_c"] - 22
        ).clip(lower=0)

        # Weekend and building type interaction
        weekend = X["day_type"].astype(str).str.lower().isin(
            ["weekend", "saturday", "sunday"]
        )

        X["weekend_building_type"] = (
            weekend.astype(str) + "_" +
            X["building_type"].astype(str)
        )

        return X


NUMERIC_FEATURES = [
    "floor_area_m2",
    "year_built",
    "floors",
    "occupancy_pct",
    "month",
    "avg_temp_c",
    "humidity_pct",
    "solar_panels",
    "led_lighting_pct",
    "ev_chargers",
    "building_age_years",
    "cooling_degrees"
]

CATEGORICAL_FEATURES = [
    "building_type",
    "city",
    "day_type",
    "hvac_type",
    "insulation",
    "weekend_building_type"
]


def build_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    column_transformer = ColumnTransformer([
        ("numeric", numeric_pipeline, NUMERIC_FEATURES),
        ("categorical", categorical_pipeline, CATEGORICAL_FEATURES)
    ])

    return Pipeline([
        ("feature_engineering", BuildingFeatureEngineer()),
        ("preprocessor", column_transformer)
    ])


def prepare_features(df):

    return df.drop(
        columns=[
            "id",
            "energy_mwh",
            "peak_overload"
        ],
        errors="ignore"
    ).copy()
