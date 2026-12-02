"""Send a batch of taxi requests to populate API monitoring data."""

import click
import pandas as pd
import requests

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
DATA_PATH = "data/green_tripdata_2024-01.parquet"
PREDICTION_URL = "http://127.0.0.1:8000/predict"


def send_sample_requests(count: int = 20, shifted: bool = False) -> None:
    if count < 1:
        raise ValueError("Request count must be at least one.")

    data = pd.read_parquet(DATA_PATH, columns=FEATURES).dropna(subset=FEATURES)
    data = data[
        (data["PULocationID"] > 0)
        & (data["DOLocationID"] > 0)
        & data["trip_distance"].between(0.5, 20)
    ]
    if count > len(data):
        raise ValueError(
            f"Requested {count} samples, but only {len(data)} valid rows are available."
        )

    samples = data.sample(n=count, random_state=42)
    if shifted:
        samples["trip_distance"] *= 3

    for index, row in enumerate(samples.itertuples(index=False), start=1):
        payload = {
            "PULocationID": int(row.PULocationID),
            "DOLocationID": int(row.DOLocationID),
            "trip_distance": float(row.trip_distance),
        }
        response = requests.post(PREDICTION_URL, json=payload, timeout=10)
        response.raise_for_status()
        print(f"Request {index}: {response.json()['trip_duration_minutes']:.2f} minutes")


@click.command()
@click.option("--count", type=int, default=20, help="Number of requests to send.")
@click.option(
    "--shifted",
    is_flag=True,
    help="Multiply trip distances by three to simulate input drift.",
)
def main(count: int, shifted: bool) -> None:
    """Send sample taxi requests to the prediction API."""
    send_sample_requests(count=count, shifted=shifted)


if __name__ == "__main__":
    main()
