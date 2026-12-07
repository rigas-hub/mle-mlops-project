"""Export the MLflow production model for use in a portable API container."""

import os
from pathlib import Path

import joblib
import mlflow
from dotenv import load_dotenv

from src.config import DEFAULT_TRACKING_URI, MODEL_ALIAS, REGISTERED_MODEL_NAME

OUTPUT_PATH = Path("models") / "production.joblib"


def export_production_model() -> Path:
    load_dotenv()
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    model_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME") or REGISTERED_MODEL_NAME
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS") or MODEL_ALIAS

    mlflow.set_tracking_uri(tracking_uri)
    model = mlflow.sklearn.load_model(f"models:/{model_name}@{model_alias}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, OUTPUT_PATH)
    return OUTPUT_PATH


if __name__ == "__main__":
    print(f"Exported production model to {export_production_model()}")
