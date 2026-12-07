import unittest

import pandas as pd

from src.train import FEATURES, TARGET, preprocess, train_model


class PreprocessTests(unittest.TestCase):
    def test_filters_invalid_trips_and_selects_model_columns(self):
        pickup = pd.Timestamp("2024-01-01 10:00:00")
        df = pd.DataFrame(
            [
                (pickup, 10, 1, 1.0, 2),
                (pickup, 0.5, 2, 1.0, 2),
                (pickup, 61, 3, 1.0, 2),
                (pickup, 10, 4, 0.05, 2),
                (pickup, 10, 5, 101.0, 2),
            ],
            columns=[
                "lpep_pickup_datetime",
                "duration_minutes",
                "PULocationID",
                "trip_distance",
                "DOLocationID",
            ],
        )
        df["lpep_dropoff_datetime"] = df["lpep_pickup_datetime"] + pd.to_timedelta(
            df["duration_minutes"], unit="m"
        )

        processed = preprocess(df)

        self.assertEqual(list(processed.columns), FEATURES + [TARGET])
        self.assertEqual(len(processed), 1)
        self.assertEqual(processed.iloc[0][TARGET], 10)
        self.assertEqual(processed.iloc[0]["PULocationID"], "1")
        self.assertEqual(processed.iloc[0]["DOLocationID"], "2")

    def test_does_not_modify_input_dataframe(self):
        pickup = pd.Timestamp("2024-01-01 10:00:00")
        df = pd.DataFrame(
            {
                "lpep_pickup_datetime": [pickup],
                "lpep_dropoff_datetime": [pickup + pd.Timedelta(minutes=10)],
                "PULocationID": [1],
                "DOLocationID": [2],
                "trip_distance": [1.0],
            }
        )
        original = df.copy()

        preprocess(df)

        pd.testing.assert_frame_equal(df, original)


class TrainModelTests(unittest.TestCase):
    def test_trains_pipeline_and_returns_metrics(self):
        pickup = pd.Timestamp("2024-01-01 10:00:00")
        df = pd.DataFrame(
            {
                "lpep_pickup_datetime": [pickup] * 10,
                "lpep_dropoff_datetime": [
                    pickup + pd.Timedelta(minutes=5 + index) for index in range(10)
                ],
                "PULocationID": [index % 3 for index in range(10)],
                "DOLocationID": [index % 4 for index in range(10)],
                "trip_distance": [1.0 + index for index in range(10)],
            }
        )

        pipeline, metrics = train_model(df)

        self.assertEqual(
            set(metrics), {"rmse_train", "rmse_test", "rows_after_filtering"}
        )
        self.assertEqual(metrics["rows_after_filtering"], 10)
        self.assertGreaterEqual(metrics["rmse_train"], 0)
        self.assertGreaterEqual(metrics["rmse_test"], 0)
        prediction = pipeline.predict(
            [{"PULocationID": "1", "DOLocationID": "2", "trip_distance": 3.0}]
        )
        self.assertEqual(len(prediction), 1)


if __name__ == "__main__":
    unittest.main()
