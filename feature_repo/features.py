from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32


route = Entity(
    name="route",
    join_keys=["route"],
    value_type=ValueType.STRING,
)

airline = Entity(
    name="airline",
    join_keys=["op_unique_carrier"],
    value_type=ValueType.STRING,
)

origin_airport = Entity(
    name="origin_airport",
    join_keys=["origin"],
    value_type=ValueType.STRING,
)

flight_stats_source = FileSource(
    path="../data/processed/flight_features_for_feast.parquet",
    timestamp_field="event_timestamp",
)

route_features = FeatureView(
    name="route_features",
    entities=[route],
    ttl=timedelta(days=365),
    schema=[
        Field(name="route_avg_arr_delay", dtype=Float32),
        Field(name="route_delay_rate", dtype=Float32),
        Field(name="route_critical_rate", dtype=Float32),
    ],
    source=flight_stats_source,
)

airline_features = FeatureView(
    name="airline_features",
    entities=[airline],
    ttl=timedelta(days=365),
    schema=[
        Field(name="airline_avg_arr_delay", dtype=Float32),
        Field(name="airline_delay_rate", dtype=Float32),
        Field(name="airline_critical_rate", dtype=Float32),
    ],
    source=flight_stats_source,
)

origin_airport_features = FeatureView(
    name="origin_airport_features",
    entities=[origin_airport],
    ttl=timedelta(days=365),
    schema=[
        Field(name="origin_avg_arr_delay", dtype=Float32),
        Field(name="origin_delay_rate", dtype=Float32),
        Field(name="origin_critical_rate", dtype=Float32),
    ],
    source=flight_stats_source,
)