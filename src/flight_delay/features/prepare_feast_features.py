import pandas as pd

from src.flight_delay.config import PROCESSED_DATA_PATH, PROJECT_ROOT


FEAST_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "flight_features_for_feast.parquet"


def build_delay_aggregates(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["event_timestamp"] = pd.to_datetime(df["flight_date"])
    df["is_delayed"] = (df["arr_delay"] > 15).astype(int)
    df["is_critical"] = (df["arr_delay"] > 60).astype(int)

    base = df[
        [
            "route",
            "op_unique_carrier",
            "origin",
            "event_timestamp",
        ]
    ].drop_duplicates()

    route_features = (
        df.groupby(["route", "event_timestamp"], as_index=False)
        .agg(
            route_avg_arr_delay=("arr_delay", "mean"),
            route_delay_rate=("is_delayed", "mean"),
            route_critical_rate=("is_critical", "mean"),
        )
    )

    airline_features = (
        df.groupby(["op_unique_carrier", "event_timestamp"], as_index=False)
        .agg(
            airline_avg_arr_delay=("arr_delay", "mean"),
            airline_delay_rate=("is_delayed", "mean"),
            airline_critical_rate=("is_critical", "mean"),
        )
    )

    origin_features = (
        df.groupby(["origin", "event_timestamp"], as_index=False)
        .agg(
            origin_avg_arr_delay=("arr_delay", "mean"),
            origin_delay_rate=("is_delayed", "mean"),
            origin_critical_rate=("is_critical", "mean"),
        )
    )

    features = (
        base.merge(
            route_features,
            on=["route", "event_timestamp"],
            how="left",
        )
        .merge(
            airline_features,
            on=["op_unique_carrier", "event_timestamp"],
            how="left",
        )
        .merge(
            origin_features,
            on=["origin", "event_timestamp"],
            how="left",
        )
    )

    return features


def main() -> None:
    if not PROCESSED_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {PROCESSED_DATA_PATH}. "
            "Run python -m src.flight_delay.data.prepare_dataset first."
        )

    df = pd.read_parquet(PROCESSED_DATA_PATH)
    features = build_delay_aggregates(df)

    FEAST_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEAST_DATA_PATH, index=False)

    print(f"Saved Feast features: {FEAST_DATA_PATH}")
    print(features.head())


if __name__ == "__main__":
    main()