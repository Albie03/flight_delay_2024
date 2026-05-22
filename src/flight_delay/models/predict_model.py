import mlflow.pyfunc
import pandas as pd

from src.flight_delay.config import CLASS_NAMES, REGISTERED_MODEL_NAME


MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}/2"


def main() -> None:
    model = mlflow.pyfunc.load_model(MODEL_URI)

    sample = pd.DataFrame(
        [
            {
                "op_unique_carrier": "AA",
                "origin": "CLT",
                "dest": "PHX",
                "route": "CLT_PHX",
                "distance": 1773.0,
                "month": 1,
                "day_of_week": 1,
                "departure_hour": 16,

                "route_avg_arr_delay": -17.0,
                "route_delay_rate": 0.0,
                "route_critical_rate": 0.0,

                "airline_avg_arr_delay": 2.5,
                "airline_delay_rate": 0.2,
                "airline_critical_rate": 0.05,

                "origin_avg_arr_delay": 1.8,
                "origin_delay_rate": 0.15,
                "origin_critical_rate": 0.03,
            }
        ]
    )

    prediction = int(model.predict(sample)[0])
    class_name = CLASS_NAMES[prediction]

    print("Model URI:")
    print(MODEL_URI)

    print("\nInput:")
    print(sample)

    print("\nPrediction:")
    print(prediction)

    print("\nClass name:")
    print(class_name)


if __name__ == "__main__":
    main()