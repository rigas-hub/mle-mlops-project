import csv
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
from fastapi.testclient import TestClient

from src import api


class StubModel:
    def __init__(self):
        self.features = None

    def predict(self, features):
        self.features = features
        return [12.5]


class PredictionApiTests(unittest.TestCase):
    def setUp(self):
        self.model = StubModel()
        self.loader_patcher = patch.object(
            api, "load_production_model", return_value=self.model
        )
        self.loader_patcher.start()
        self.log_dir = tempfile.TemporaryDirectory()
        self.log_path = Path(self.log_dir.name) / "requests.csv"
        self.log_patcher = patch.object(api, "REQUEST_LOG_PATH", self.log_path)
        self.log_patcher.start()
        self.client = TestClient(api.app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        self.loader_patcher.stop()
        self.log_patcher.stop()
        self.log_dir.cleanup()

    def test_metrics_endpoint_is_available(self):
        response = self.client.get("/metrics")
        self.assertEqual(response.status_code, 200)
        self.assertIn("taxi_api_prediction_requests_total", response.text)

    def test_load_production_model_uses_model_path_when_set(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_path = Path(temp_dir) / "production.joblib"
            joblib.dump(self.model, model_path)

            with patch.dict(os.environ, {"MODEL_PATH": str(model_path)}):
                loaded_model = api.load_production_model()

        self.assertIsInstance(loaded_model, StubModel)

    def test_predict_converts_location_ids_and_returns_duration(self):
        response = self.client.post(
            "/predict",
            json={
                "PULocationID": 1,
                "DOLocationID": 2,
                "trip_distance": 3.0,
            },
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"trip_duration_minutes": 12.5})
        self.assertEqual(
            self.model.features,
            [
                {
                    "PULocationID": "1",
                    "DOLocationID": "2",
                    "trip_distance": 3.0,
                }
            ],
        )
        with self.log_path.open(newline="", encoding="utf-8") as csv_file:
            logged_rows = list(csv.DictReader(csv_file))
        self.assertEqual(
            logged_rows,
            [
                {
                    "PULocationID": "1",
                    "DOLocationID": "2",
                    "trip_distance": "3.0",
                }
            ],
        )

    def test_predict_rejects_non_positive_distance(self):
        response = self.client.post(
            "/predict",
            json={
                "PULocationID": 1,
                "DOLocationID": 2,
                "trip_distance": 0,
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assertFalse(self.log_path.exists())

    def test_health(self):
        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})


if __name__ == "__main__":
    unittest.main()
