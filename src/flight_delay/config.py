from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "flight_data_2024_sample.csv"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "flight_delay_training.parquet"

EXPERIMENT_NAME = "Flight Delay Classification"
REGISTERED_MODEL_NAME = "flight-delay-classifier"

RANDOM_STATE = 42
TEST_SIZE = 0.2

TARGET_COLUMN = "delay_category"

CLASS_LABELS = {
    "no_delay": 0,
    "delay": 1,
    "critical": 2,
}

CLASS_NAMES = {
    0: "no_delay",
    1: "delay",
    2: "critical",
}