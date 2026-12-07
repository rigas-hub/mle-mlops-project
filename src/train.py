import hashlib
import logging
import os
import subprocess
from pathlib import Path

import click
import mlflow
import pandas as pd
import yaml
from dotenv import load_dotenv
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from src.config import DEFAULT_TRACKING_URI, MODEL_ALIAS, REGISTERED_MODEL_NAME

FEATURES = ["PULocationID", "DOLocationID", "trip_distance"]
TARGET = "trip_duration_minutes"
EXPERIMENT_NAME = "green-taxi-monitoring"
MODEL_ARTIFACT_NAME = "linear regression pipeline"
TEST_SIZE = 0.2
RANDOM_STATE = 42


def get_dvc_data_version(data_path):
    dvc_file = data_path.with_name(f"{data_path.name}.dvc")
    if not dvc_file.is_file():
        raise FileNotFoundError(f"No DVC metadata found: {dvc_file}")

    if not data_path.is_file():
        subprocess.run(["dvc", "pull", str(dvc_file)], check=True)

    with dvc_file.open(encoding="utf-8") as file:
        output = yaml.safe_load(file)["outs"][0]

    hash_type = output.get("hash", "md5")
    data_hash = output[hash_type]
    digest = hashlib.new(hash_type)
    with data_path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != data_hash:
        raise ValueError(f"{data_path} does not match its DVC hash in {dvc_file}")

    return hash_type, data_hash


def load_taxi_data(color, year, month):
    data_path = Path("data") / f"{color}_tripdata_{year}-{month:02d}.parquet"
    hash_type, data_hash = get_dvc_data_version(data_path)
    return pd.read_parquet(data_path), hash_type, data_hash


# Calculate duration, remove outliers, and treat the location IDs as categories
def preprocess(df):
    # Work on a copy so the caller's DataFrame is not changed.
    df = df.copy()
    df[TARGET] = (
        df["lpep_dropoff_datetime"] - df["lpep_pickup_datetime"]
    ).dt.total_seconds() / 60
    df = df[(df[TARGET] >= 1) & (df[TARGET] <= 60)]
    df = df[df["trip_distance"].between(0.1, 100)]
    df[["PULocationID", "DOLocationID"]] = df[["PULocationID", "DOLocationID"]].astype(
        str
    )
    df = df[FEATURES + [TARGET]]
    return df


def train_model(df):
    df_processed = preprocess(df)
    y = df_processed[TARGET]
    X = df_processed.drop(columns=[TARGET])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=RANDOM_STATE, test_size=TEST_SIZE
    )

    X_train = X_train.to_dict(orient="records")
    X_test = X_test.to_dict(orient="records")

    pipeline = make_pipeline(
        DictVectorizer(),
        LinearRegression(),
    )
    pipeline.fit(X_train, y_train)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test = pipeline.predict(X_test)

    metrics = {
        "rmse_train": root_mean_squared_error(y_train, y_pred_train),
        "rmse_test": root_mean_squared_error(y_test, y_pred_test),
        "rows_after_filtering": len(df_processed),
    }
    return pipeline, metrics


def configure_mlflow():
    load_dotenv()

    # Reduce utility log noise without hiding warnings about model packaging.
    logging.getLogger("mlflow.utils").setLevel(logging.WARNING)
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI") or DEFAULT_TRACKING_URI
    experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME") or EXPERIMENT_NAME
    developer = os.getenv("MLFLOW_DEVELOPER") or "rigas"
    mlflow.set_tracking_uri(tracking_uri)

    exp = mlflow.get_experiment_by_name(experiment_name)

    if exp is None:
        experiment_id = mlflow.create_experiment(
            name=experiment_name,
            tags={"developer": developer},
        )
        print(f"Created experiment: {experiment_name} (ID: {experiment_id})")
    else:
        print(f"Using existing experiment: {experiment_name} (ID: {exp.experiment_id})")

    mlflow.set_experiment(experiment_name)
    return developer


def log_model(
    pipeline, metrics, color, year, month, developer, dvc_hash_type, dvc_hash
):
    registered_model_name = (
        os.getenv("MLFLOW_REGISTERED_MODEL_NAME") or REGISTERED_MODEL_NAME
    )
    model_alias = os.getenv("MLFLOW_MODEL_ALIAS") or MODEL_ALIAS

    with mlflow.start_run():
        mlflow.set_tags(
            {
                "model": "linear regression",
                "developer": developer,
                "year": str(year),
                "month": str(month),
                "dataset": f"{color}-taxi",
                "features": ",".join(FEATURES),
                "target": TARGET,
                "dvc_data_file": f"data/{color}_tripdata_{year}-{month:02d}.parquet",
                "dvc_metadata_file": (
                    f"data/{color}_tripdata_{year}-{month:02d}.parquet.dvc"
                ),
            }
        )
        mlflow.log_params(
            {
                "dvc_hash_type": dvc_hash_type,
                "dvc_hash": dvc_hash,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
            }
        )
        # "rmse" is the test RMSE; the production-alias comparison reads it.
        mlflow.log_metrics(
            {
                "rmse": metrics["rmse_test"],
                "rmse_train": metrics["rmse_train"],
                "rows_after_filtering": metrics["rows_after_filtering"],
            }
        )
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name=MODEL_ARTIFACT_NAME,
            serialization_format="skops",
        )
        active_run = mlflow.active_run()
        if active_run is None:
            raise RuntimeError("MLflow run ended before model registration.")

        client = MlflowClient()
        try:
            client.create_registered_model(
                name=registered_model_name,
                tags={"framework": "scikit-learn"},
                description="Model to predict ride duration in NYC",
            )
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
            print(f"Registered model {registered_model_name} already exists. Reusing it.")

        model_version = client.create_model_version(
            name=registered_model_name,
            source=model_info.model_uri,
            model_id=model_info.model_id,
            run_id=active_run.info.run_id,
        )
        print(
            f"Registered model: {registered_model_name}, "
            f"version {model_version.version}"
        )

        try:
            aliased_version = client.get_model_version_by_alias(
                name=registered_model_name,
                alias=model_alias,
            )
        except MlflowException as exc:
            if exc.error_code not in {
                "RESOURCE_DOES_NOT_EXIST",
                "INVALID_PARAMETER_VALUE",
            }:
                raise
            aliased_version = None

        should_promote = aliased_version is None
        if aliased_version is not None:
            current_rmse = None
            if aliased_version.run_id:
                current_rmse = client.get_run(aliased_version.run_id).data.metrics.get(
                    "rmse"
                )

            if current_rmse is None:
                print(
                    f"Did not update alias {model_alias}: "
                    f"the currently aliased version has no recorded RMSE."
                )
            elif metrics["rmse_test"] < current_rmse:
                should_promote = True
            else:
                print(
                    f"Did not update alias {model_alias}: candidate RMSE "
                    f"{metrics['rmse_test']:.4f} is not lower than current "
                    f"RMSE {current_rmse:.4f}."
                )

        if should_promote:
            client.set_registered_model_alias(
                name=registered_model_name,
                version=model_version.version,
                alias=model_alias,
            )
            print(f"Promoted version {model_version.version} to alias {model_alias}.")


def write_cml_metrics(metrics):
    Path("metrics.txt").write_text(
        "\n".join(
            [
                "# Training Metrics",
                "",
                f"- RMSE on the train set: {metrics['rmse_train']:.4f}",
                f"- RMSE on the test set: {metrics['rmse_test']:.4f}",
                f"- Rows after filtering: {metrics['rows_after_filtering']}",
                "",
            ]
        ),
        encoding="utf-8",
    )


@click.command()
@click.option(
    "--cml-run/--no-cml-run",
    default=False,
    help="Write metrics.txt for a CML pull request report.",
)
@click.option(
    "--color",
    default="green",
    help="Type of the NYC Taxi data, e.g. green or yellow."
)
@click.option(
    "--year",
    default=2024,
    help="Year of the data."
)
@click.option(
    "--month",
    default=1,
    help="Month of the data."
)
def main(cml_run, color, year, month):
    """Train a Green Taxi trip duration model."""
    df, dvc_hash_type, dvc_hash = load_taxi_data(color, year, month)
    developer = configure_mlflow()

    pipeline, metrics = train_model(df)
    log_model(
        pipeline,
        metrics,
        color,
        year,
        month,
        developer,
        dvc_hash_type,
        dvc_hash,
    )

    if cml_run:
        write_cml_metrics(metrics)


if __name__ == "__main__":
    main()
