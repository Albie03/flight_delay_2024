import pandas as pd

from src.flight_delay.config import TARGET_COLUMN


CATEGORICAL_FEATURES = [
    "op_unique_carrier",
    "origin",
    "dest",
    "route",
]

NUMERIC_FEATURES = [
    "distance",
    "month",
    "day_of_week",
    "departure_hour",
]

FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    return X, y