from datetime import datetime
import json

import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI
from feast import FeatureStore
from pydantic import BaseModel, Field

from src.flight_delay.config import CLASS_NAMES, PROJECT_ROOT, REGISTERED_MODEL_NAME


MODEL_URI = f"models:/{REGISTERED_MODEL_NAME}/2"
FEATURE_REPO_PATH = PROJECT_ROOT / "feature_repo"
PREDICTION_LOG_FILE = PROJECT_ROOT / "prediction_logs.jsonl"


app = FastAPI(title="Flight Delay Prediction API")

model = mlflow.pyfunc.load_model(MODEL_URI)
feature_store = FeatureStore(repo_path=str(FEATURE_REPO_PATH))


class FlightInput(BaseModel):
    op_unique_carrier: str = Field(..., examples=["AA"])
    origin: str = Field(..., examples=["CLT"])
    dest: str = Field(..., examples=["PHX"])
    distance: float = Field(..., examples=[1773.0])
    month: int = Field(..., ge=1, le=12, examples=[1])
    day_of_week: int = Field(..., ge=0, le=6, examples=[1])
    departure_hour: int = Field(..., ge=0, le=23, examples=[16])


class PredictionOutput(BaseModel):
    prediction: int
    class_name: str
    model_uri: str
    feast_features: dict


def get_feast_features(route: str, airline: str, origin: str) -> dict:
    feature_vector = feature_store.get_online_features(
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


@app.get("/")
def home():
    return {
        "message": "Flight Delay Prediction API is running",
        "model_uri": MODEL_URI,
    }


@app.post("/predict", response_model=PredictionOutput)
def predict(data: FlightInput):
    route = f"{data.origin}_{data.dest}"

    feast_features = get_feast_features(
        route=route,
        airline=data.op_unique_carrier,
        origin=data.origin,
    )

    model_input = {
        "op_unique_carrier": data.op_unique_carrier,
        "origin": data.origin,
        "dest": data.dest,
        "route": route,
        "distance": data.distance,
        "month": data.month,
        "day_of_week": data.day_of_week,
        "departure_hour": data.departure_hour,
        **feast_features,
    }

    input_df = pd.DataFrame([model_input])

    prediction = int(model.predict(input_df)[0])

    result = {
        "prediction": prediction,
        "class_name": CLASS_NAMES[prediction],
        "model_uri": MODEL_URI,
        "feast_features": feast_features,
    }

    log_record = {
        "timestamp": datetime.utcnow().isoformat(),
        "input": data.model_dump(),
        "model_input": model_input,
        "output": result,
    }

    with open(PREDICTION_LOG_FILE, "a", encoding="utf-8") as log_file:
        log_file.write(json.dumps(log_record) + "\n")

    return result