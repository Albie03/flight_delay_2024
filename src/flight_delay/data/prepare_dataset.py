import pandas as pd

from src.flight_delay.config import PROCESSED_DATA_PATH, RAW_DATA_PATH, TARGET_COLUMN


REQUIRED_COLUMNS = [
    "fl_date",
    "op_unique_carrier",
    "origin",
    "dest",
    "crs_dep_time",
    "arr_delay",
    "distance",
]


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [column.strip().lower() for column in df.columns]
    return df


def delay_category(delay_minutes: float) -> str:
    if delay_minutes <= 15:
        return "no_delay"
    if delay_minutes <= 60:
        return "delay"
    return "critical"


def add_historical_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["is_delayed"] = (df["arr_delay"] > 15).astype(int)
    df["is_critical"] = (df["arr_delay"] > 60).astype(int)

    route_features = (
        df.groupby("route")
        .agg(
            route_avg_arr_delay=("arr_delay", "mean"),
            route_delay_rate=("is_delayed", "mean"),
            route_critical_rate=("is_critical", "mean"),
        )
        .reset_index()
    )

    airline_features = (
        df.groupby("op_unique_carrier")
        .agg(
            airline_avg_arr_delay=("arr_delay", "mean"),
            airline_delay_rate=("is_delayed", "mean"),
            airline_critical_rate=("is_critical", "mean"),
        )
        .reset_index()
    )

    origin_features = (
        df.groupby("origin")
        .agg(
            origin_avg_arr_delay=("arr_delay", "mean"),
            origin_delay_rate=("is_delayed", "mean"),
            origin_critical_rate=("is_critical", "mean"),
        )
        .reset_index()
    )

    df = df.merge(route_features, on="route", how="left")
    df = df.merge(airline_features, on="op_unique_carrier", how="left")
    df = df.merge(origin_features, on="origin", how="left")

    df = df.drop(columns=["is_delayed", "is_critical"])

    return df


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    df = normalize_columns(df)

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    df = df[REQUIRED_COLUMNS].copy()
    df = df.dropna(subset=["arr_delay", "crs_dep_time", "distance"])

    df = df.rename(columns={"fl_date": "flight_date"})
    df["flight_date"] = pd.to_datetime(df["flight_date"])

    df["month"] = df["flight_date"].dt.month
    df["day_of_week"] = df["flight_date"].dt.dayofweek

    dep_time = df["crs_dep_time"].astype(int).astype(str).str.zfill(4)
    df["departure_hour"] = dep_time.str[:2].astype(int).clip(0, 23)

    df["route"] = df["origin"] + "_" + df["dest"]

    df[TARGET_COLUMN] = df["arr_delay"].apply(delay_category)

    df = add_historical_features(df)

    return df


def main() -> None:
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {RAW_DATA_PATH}. "
            "Move flight_data_2024_sample.csv into data/raw."
        )

    df = pd.read_csv(RAW_DATA_PATH)
    prepared_df = prepare_features(df)

    PROCESSED_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    prepared_df.to_parquet(PROCESSED_DATA_PATH, index=False)

    print(f"Saved processed dataset: {PROCESSED_DATA_PATH}")
    print(prepared_df[TARGET_COLUMN].value_counts())
    print("Columns:")
    print(prepared_df.columns.tolist())


if __name__ == "__main__":
    main()