"""Generate an input-data drift report for taxi API requests."""

from pathlib import Path

import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from src.train import FEATURES, load_taxi_data, preprocess

REQUEST_LOG_PATH = Path("monitoring") / "requests.csv"
REPORT_PATH = Path("monitoring") / "reports" / "taxi_data_drift_report.html"
MIN_CURRENT_ROWS = 5


def load_reference_features(color="green", year=2024, month=1) -> pd.DataFrame:
    """Load DVC-verified taxi data and apply the training preprocessing.

    The drift report uses this as its reference, and the sample-request script
    draws its requests from it, so both see the same filtered distribution.
    """
    raw, _, _ = load_taxi_data(color, year, month)
    raw = raw.dropna(subset=FEATURES)
    raw = raw[(raw["PULocationID"] > 0) & (raw["DOLocationID"] > 0)]
    return preprocess(raw)[FEATURES].copy()


def generate_report() -> Path:
    if not REQUEST_LOG_PATH.exists():
        raise FileNotFoundError(
            "The API request log is missing. Send successful prediction requests "
            "before generating the report."
        )

    reference = load_reference_features()

    current = pd.read_csv(REQUEST_LOG_PATH)
    missing_features = [feature for feature in FEATURES if feature not in current]
    if missing_features:
        raise ValueError(f"Request log is missing feature columns: {missing_features}")

    current = current[FEATURES].dropna().copy()
    current["PULocationID"] = current["PULocationID"].astype(str)
    current["DOLocationID"] = current["DOLocationID"].astype(str)

    if len(current) < MIN_CURRENT_ROWS:
        raise ValueError(
            f"The request log needs at least {MIN_CURRENT_ROWS} valid rows; "
            f"found {len(current)}."
        )

    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=reference, current_data=current)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(REPORT_PATH))
    return REPORT_PATH


if __name__ == "__main__":
    print(f"Wrote Evidently report to {generate_report()}")
