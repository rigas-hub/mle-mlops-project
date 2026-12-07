import csv
import os
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter
from typing import Any

import joblib
import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, ConfigDict, Field
from starlette.responses import Response

from src.config import DEFAULT_TRACKING_URI, MODEL_ALIAS, REGISTERED_MODEL_NAME

REQUEST_LOG_PATH = Path("monitoring") / "requests.csv"
REQUEST_LOG_LOCK = threading.Lock()

PREDICTION_REQUESTS = Counter(
    "taxi_api_prediction_requests_total",
    "Total number of successful taxi prediction requests.",
)
PREDICTION_LATENCY = Histogram(
    "taxi_api_prediction_latency_seconds",
    "Latency of taxi prediction requests in seconds.",
)


class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "PULocationID": 1,
                    "DOLocationID": 2,
                    "trip_distance": 3.0,
                }
            ]
        }
    )

    PULocationID: int = Field(gt=0)
    DOLocationID: int = Field(gt=0)
    trip_distance: float = Field(gt=0, allow_inf_nan=False)


class PredictionResponse(BaseModel):
    trip_duration_minutes: float


def load_production_model() -> Any:
    load_dotenv()
    model_path = os.getenv("MODEL_PATH")
    if model_path:
        return joblib.load(model_path)

    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    model_name = os.getenv("MLFLOW_REGISTERED_MODEL_NAME") or REGISTERED_MODEL_NAME
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS") or MODEL_ALIAS

    mlflow.set_tracking_uri(tracking_uri)
    return mlflow.sklearn.load_model(f"models:/{model_name}@{model_alias}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_production_model()
    yield


app = FastAPI(
    title="Taxi Trip Duration API",
    description=(
        "Predicts trip duration for historical replay. "
        "Trip distance is measured by the taximeter during the trip and is not "
        "available at pickup."
    ),
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


def append_request_log(payload: PredictionRequest) -> None:
    REQUEST_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "PULocationID": str(payload.PULocationID),
        "DOLocationID": str(payload.DOLocationID),
        "trip_distance": payload.trip_distance,
    }

    with REQUEST_LOG_LOCK:
        write_header = not REQUEST_LOG_PATH.exists() or REQUEST_LOG_PATH.stat().st_size == 0
        with REQUEST_LOG_PATH.open("a", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=row.keys())
            if write_header:
                writer.writeheader()
            writer.writerow(row)


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    start_time = perf_counter()
    features = [
        {
            "PULocationID": str(payload.PULocationID),
            "DOLocationID": str(payload.DOLocationID),
            "trip_distance": payload.trip_distance,
        }
    ]
    prediction = app.state.model.predict(features)[0]
    duration = float(prediction)
    append_request_log(payload)
    PREDICTION_REQUESTS.inc()
    PREDICTION_LATENCY.observe(perf_counter() - start_time)
    return PredictionResponse(trip_duration_minutes=duration)
