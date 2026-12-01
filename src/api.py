import os
from contextlib import asynccontextmanager
from typing import Any

import mlflow
from dotenv import load_dotenv
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
MODEL_ALIAS = "production"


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
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or "sqlite:///mlflow.db"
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


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest) -> PredictionResponse:
    features = [
        {
            "PULocationID": str(payload.PULocationID),
            "DOLocationID": str(payload.DOLocationID),
            "trip_distance": payload.trip_distance,
        }
    ]
    prediction = app.state.model.predict(features)[0]
    return PredictionResponse(trip_duration_minutes=float(prediction))
