"""Send a batch of taxi requests to populate API monitoring data."""

import click
import requests

from src.generate_evidently_report import load_reference_features

PREDICTION_URL = "http://127.0.0.1:8000/predict"


def send_sample_requests(count: int = 20, shifted: bool = False) -> None:
    if count < 1:
        raise ValueError("Request count must be at least one.")

    # Sample from the same DVC-verified, preprocessed data that the Evidently
    # report uses as its reference, so an unshifted batch should not drift.
    data = load_reference_features()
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
