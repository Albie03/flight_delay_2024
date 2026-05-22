import mlflow.pyfunc
import pandas as pd
from feast import FeatureStore

from src.flight_delay.config import CLASS_NAMES, PROJECT_ROOT, REGISTERED_MODEL_NAME


MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}/2"
FEATURE_REPO_PATH = PROJECT_ROOT / "feature_repo"


def get_feast_features(route: str, airline: str, origin: str) -> dict:
    store = FeatureStore(repo_path=str(FEATURE_REPO_PATH))

    feature_vector = store.get_online_features(
        features=[
            "route_features:route_avg_arr_delay",
            "route_features:route_delay_rate",
            "route_features:route_critical_rate",
            "airline_features:airline_avg_arr_delay",
            "airline_features:airline_delay_rate",
            "airline_features:airline_critical_rate",
            "origin_airport_features:origin_avg_arr_delay",
            "origin_airport_features:origin_delay_rate",
            "origin_airport_features:origin_critical_rate",
        ],
        entity_rows=[
            {
                "route": route,
                "op_unique_carrier": airline,
                "origin": origin,
            }
        ],
    ).to_dict()

    return {
        key: values[0]
        for key, values in feature_vector.items()
        if key not in ["route", "op_unique_carrier", "origin"]
    }


def main() -> None:
    model = mlflow.pyfunc.load_model(MODEL_URI)

    airline = "AA"
    origin = "CLT"
    dest = "PHX"
    route = f"{origin}_{dest}"

    feast_features = get_feast_features(
        route=route,
        airline=airline,
        origin=origin,
    )

    sample = {
        "op_unique_carrier": airline,
        "origin": origin,
        "dest": dest,
        "route": route,
        "distance": 1773.0,
        "month": 1,
        "day_of_week": 1,
        "departure_hour": 16,
        **feast_features,
    }

    sample_df = pd.DataFrame([sample])

    prediction = int(model.predict(sample_df)[0])
    class_name = CLASS_NAMES[prediction]

    print("Model URI:")
    print(MODEL_URI)

    print("\nFeast features:")
    print(feast_features)

    print("\nFinal model input:")
    print(sample_df)

    print("\nPrediction:")
    print(prediction)

    print("\nClass name:")
    print(class_name)


if __name__ == "__main__":
    main()