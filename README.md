# NYC Green Taxi Trip Duration MLOps Project

![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/uv-0.13.5+-DE5FE9?logo=uv&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-13ADC7?logo=dvc&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![CML](https://img.shields.io/badge/CML-00C4CC?logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![Evidently](https://img.shields.io/badge/Evidently-7B61FF?logoColor=white)
![Prometheus](https://img.shields.io/badge/Prometheus-E6522C?logo=prometheus&logoColor=white)
![Grafana](https://img.shields.io/badge/Grafana-F46800?logo=grafana&logoColor=white)

This project implements a complete MLOps workflow for predicting NYC Green Taxi trip duration. It combines reusable training code, DVC data versioning, CML-ready metric reporting, MLflow experiment tracking and model registration, an automated containerized API, Prometheus metrics, Grafana dashboards, and Evidently drift reports.

## What This Project Demonstrates

- Reusable training code refactored from notebook experimentation.
- Verified, DVC-versioned training data and reproducible training commands.
- Optional CML metric-file support for training runs.
- MLflow experiment tracking and model registration.
- Promotion of an improved model through a `production` alias.
- Prediction serving through a validated FastAPI endpoint.
- Containerized API deployment alongside Prometheus and Grafana.
- Input-data drift analysis with Evidently.
- GitHub Actions runs linting, unit tests, and training; it publishes training metrics in the workflow summary, as an artifact, and (for pull requests) as a CML comment for manual comparison.

## Project Overview

| File / Folder | Description |
|---|---|
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied notebook for Green Taxi trip-duration experimentation. |
| [**Project Description**](project-description.md) | Assignment goals, deliverables, suggested workflow, and bonus ideas. |
| [**Training Code**](src/train.py) | DVC verification, preprocessing, training, MLflow logging, and model registration. |
| [**Prediction API**](src/api.py) | FastAPI application with health, prediction, logging, and Prometheus endpoints. |
| [**Monitoring**](monitoring/) | Prometheus configuration, Grafana provisioning, and Evidently output. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**data/**](data/) | DVC metadata for versioned taxi Parquet datasets. |
| [**tests/**](tests/) | Unit tests for preprocessing, training, and API behavior. |
| [**.github/workflows/**](.github/workflows/) | GitHub Actions for linting and training/API tests. |
| [**Dockerfile**](Dockerfile) | Production image for the FastAPI application. |
| [**docker-compose.yaml**](docker-compose.yaml) | API, Prometheus, and Grafana local stack. |
| [**pyproject.toml**](pyproject.toml) | Python requirements and development dependencies. |
| [**uv.lock**](uv.lock) | Reproducible dependency lock file. |
| [**.env.example**](.env.example) | Template for local MLflow configuration. |

## Project Flow

```mermaid
flowchart TD
    A["DVC-versioned<br>Green Taxi data"] --> B["Preprocess and filter<br>training records"]
    B --> C["Train Linear Regression<br>pipeline"]
    C --> D["Log parameters and RMSE<br>to MLflow"]
    C --> L["Optionally write<br>metrics.txt for CML"]
    D --> E["Register model and<br>update production alias"]
    E --> F["Export portable model"]
    F --> G["Serve predictions<br>with FastAPI"]
    G --> H["Prometheus metrics"]
    G --> I["API request log"]
    H --> J["Grafana dashboard"]
    I --> K["Evidently drift report"]
```

## Local Services

| Service | Local URL |
|---|---|
| MLflow UI | <http://127.0.0.1:5000> |
| Prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| API health check | <http://127.0.0.1:8000/health> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana dashboard | <http://127.0.0.1:3000/d/taxi-api-monitoring/taxi-api-monitoring> |

Grafana's first local login is `admin` / `admin`. These credentials and services are intended for local development, not public deployment.

## Prerequisites

- Python 3.13.17 or newer within Python 3.13.
- [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer.
- Docker Desktop for the containerized API and monitoring stack.
- Git; access to the configured DVC remote is needed only for datasets not committed to Git.

The command examples use Bash. On Windows, run them in Git Bash or WSL.

Run all commands from the repository root. The scripts in `src/` import each other, so they are started as modules (`python -m src.<script>`), not by file path.

## Setup

### 1. Clone the Repository

```bash
git clone <copied-ssh-url>
cd <repo-name>
```

Replace `<repo-name>` with the local repository folder name.

### 2. Install Dependencies

```bash
uv sync
```

This creates `.venv/` and installs the locked runtime and development dependencies.

### 3. Create the Environment File

```bash
cp .env.example .env
```

The default configuration uses a local SQLite MLflow store:

| Variable | Purpose | Default |
|---|---|---|
| `MLFLOW_TRACKING_URI` | MLflow tracking database | `sqlite:///mlflow.db` |
| `MLFLOW_EXPERIMENT_NAME` | Experiment used for training | `green-taxi-monitoring` |
| `MLFLOW_DEVELOPER` | Developer tag recorded on runs | `rigas` |
| `MLFLOW_REGISTERED_MODEL_NAME` | Registered MLflow model name | `green-taxi-ride-duration` |
| `MLFLOW_MODEL_ALIAS` | Alias used by the API | `production` |

Keep `.env` local and never commit secrets or environment-specific configuration.

### 4. Open the Repository in VS Code

```bash
code .
```

Open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the notebook kernel.

## Development Overview

### Training Data

Most taxi datasets are stored outside Git and tracked with DVC. The default January 2024 dataset is an exception: it is committed directly to Git so a fresh checkout and GitHub Actions can run the default training and monitoring workflows without access to the local DVC remote.

```text
data/green_tripdata_2024-01.parquet
```

The matching DVC metadata file is [data/green_tripdata_2024-01.parquet.dvc](data/green_tripdata_2024-01.parquet.dvc). The training script verifies the checked-out file against its DVC hash. For other datasets tracked only by DVC, the script pulls the file if it is missing; retrieving those files requires access to the configured DVC remote.

The model uses:

- `PULocationID`
- `DOLocationID`
- `trip_distance`

The target is `trip_duration_minutes`, calculated from pickup and dropoff timestamps. Preprocessing retains trips between 1 and 60 minutes and trip distances between 0.1 and 100 miles. Location IDs are converted to strings so they are treated as categorical features.

### Model Training

The training pipeline uses `DictVectorizer` followed by `LinearRegression`. The script creates an 80/20 train/test split, calculates train and test RMSE, and registers a model version. Each MLflow run records the DVC data hash, the split settings (`test_size`, `random_state`), the test RMSE (`rmse`, used for promotion), the train RMSE (`rmse_train`), and the number of rows after filtering.

Start the MLflow server from the repository root:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Run training for January 2024 Green Taxi data:

```bash
uv run python -m src.train
```

Use the CLI options to select another available DVC dataset:

```bash
uv run python -m src.train --color green --year 2024 --month 2
```

The script only assigns or replaces the `production` alias when a candidate RMSE is lower than the currently aliased model.

### Training Metrics in GitHub Actions

Training can write CML-readable metrics with:

```bash
uv run python -m src.train --cml-run
```

This creates `metrics.txt` with the train RMSE, test RMSE, and the number of rows after filtering. The training GitHub Actions workflow runs this command after the unit tests and adds the metrics to the workflow run summary. It also uploads `metrics.txt` as a downloadable artifact (retained for 30 days), so you can compare RMSE values across runs and spot regressions. On pull requests, CML posts the same metrics as a comment on the pull request. The workflow reports the metrics but does not automatically fail when RMSE increases; comparisons are manual.

The January 2024 dataset is committed to Git, so the workflow uses the checked-out file and does not need the local DVC remote. Other datasets tracked only by DVC require a shared remote to be available to collaborators or CI.

### Tests and Linting

Run all unit tests:

```bash
uv run python -m unittest discover -s tests -v
```

Run the same Ruff check used by GitHub Actions:

```bash
uv run ruff check src tests
```

The GitHub Actions workflows run these checks for relevant pushes and pull requests.

## Serve the Prediction API

Export the MLflow production model to a portable file:

```bash
uv run python -m src.export_model
```

This writes `models/production.joblib` (generated locally, not versioned). The API loads `MODEL_PATH` when it is set, or resolves `MLFLOW_REGISTERED_MODEL_NAME@MLFLOW_MODEL_ALIAS` from MLflow when it is not.

Run the API directly:

```bash
uv run uvicorn src.api:app --reload --port 8000
```

Open <http://127.0.0.1:8000/docs> or send a request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 1, "DOLocationID": 2, "trip_distance": 3.0}'
```

Example response:

```json
{
  "trip_duration_minutes": 12.5
}
```

The location IDs must be positive integers and the trip distance must be positive. Invalid requests receive HTTP `422` and are not added to the monitoring request log.

## Run the Containerized Monitoring Stack

Make sure the production model has been exported to `models/production.joblib` (see above). Then start Docker Desktop and build and start all containers with Docker Compose:

```bash
docker compose up --build -d
```

Check the running services:

```bash
docker compose ps
docker compose logs -f api
```

If retraining promotes a new model to the `production` alias, the running API still serves the previously exported model. To deploy the new model, export it again and rebuild only the API container:

```bash
uv run python -m src.export_model
docker compose up --build -d api
```

## Monitor API Requests

The API exposes Prometheus-compatible metrics at <http://127.0.0.1:8000/metrics>.

Send a sample request batch:

```bash
uv run python -m src.send_sample_requests --count 20
```

This script verifies the Git-committed January 2024 dataset against its DVC metadata, applies the same preprocessing as training, samples completed trips from the result, and posts them to `/predict`. Because the requests come from the reference distribution, an unshifted batch should show little drift. Successful predictions increment `taxi_api_prediction_requests_total` and are included in `taxi_api_prediction_latency_seconds`.
Prometheus scrapes the API's `/metrics` endpoint (`api:8000`) every five seconds over the Compose network. This interval and the scrape target are defined in [`monitoring/prometheus.yaml`](monitoring/prometheus.yaml) (`scrape_interval: 5s`), which Docker Compose mounts into the Prometheus container. Grafana uses the Prometheus data source and the Taxi API dashboard provisioned from [`monitoring/grafana/provisioning/`](monitoring/grafana/provisioning/) and [`monitoring/taxi-api-dashboard.json`](monitoring/taxi-api-dashboard.json).

## Monitor Input Data Drift

The API appends successful prediction inputs to `monitoring/requests.csv` (generated locally, not versioned). Docker Compose mounts the `monitoring/` directory so both host scripts and the container can access the log.

Generate an Evidently input-data drift report from the requests logged in `monitoring/requests.csv`:

```bash
uv run python -m src.generate_evidently_report
```

Open the generated `monitoring/reports/taxi_data_drift_report.html` in a browser. At least five valid logged requests are required; this minimum is set by `MIN_CURRENT_ROWS` in [`src/generate_evidently_report.py`](src/generate_evidently_report.py).

The report compares API request features with DVC-verified January 2024 Green Taxi reference data after the same preprocessing. It measures input drift, not model accuracy.

> **Drift demonstration:** because the sample requests come from the reference distribution, the report above should show little drift. To demonstrate noticeable drift, clear the request log, send a batch of deliberately shifted requests, and generate the report again:

```bash
rm -f monitoring/requests.csv
uv run python -m src.send_sample_requests --count 20 --shifted
uv run python -m src.generate_evidently_report
```

The `--shifted` option multiplies sampled trip distances by three. It is a drift demonstration only and does not simulate an observed model-quality decrease.

### Future Work

> **Planned extension – automated drift monitoring:** Evidently reports are currently generated manually. A next step is to generate them on a schedule, keep their results over time, and raise alerts when chosen drift thresholds are exceeded. This workflow could be orchestrated with a tool such as Prefect. Such alerts would signal that the input data should be investigated, not that the model has necessarily failed.

## Stop Services and Clean Up

Stop the containerized stack while preserving its named volumes (`grafana-data`, `prometheus-data`):

```bash
docker compose down
```

To also delete the stored Grafana and Prometheus data, remove the volumes:

```bash
docker compose down -v
```

Stop the MLflow server and a directly started API (`uvicorn`) by pressing `Ctrl+C` in the terminals where they are running. The tracking data in `mlflow.db` and the `mlruns/` artifacts are kept for the next start.

## Repository Layout

```text
.
├── .gitignore
├── .github/workflows/
│   ├── python-lint.yaml
│   └── training-tests.yaml
├── .dvc/                   DVC configuration and cache
├── data/
│   ├── green_tripdata_2024-01.parquet       Versioned dataset exception
│   ├── green_tripdata_2024-01.parquet.dvc
│   ├── green_tripdata_2024-02.parquet.dvc
│   ├── green_tripdata_2024-05.parquet.dvc
│   └── green_tripdata_2025-02.parquet.dvc
├── monitoring/
│   ├── grafana/
│   │   └── provisioning/
│   ├── reports/             Local generated Evidently reports
│   │   └── taxi_data_drift_report.html
│   ├── prometheus.yaml
│   ├── requests.csv         Local generated API request log
│   └── taxi-api-dashboard.json
├── src/
│   ├── api.py
│   ├── config.py            Shared MLflow model name, alias, and tracking URI defaults
│   ├── export_model.py
│   ├── generate_evidently_report.py
│   ├── send_sample_requests.py
│   └── train.py
├── tests/
│   ├── test_api.py
│   └── test_train.py
├── 01-train-ml-model.ipynb
├── project-description.md
├── Dockerfile
├── docker-compose.yaml
├── pyproject.toml
├── uv.lock
├── .python-version
├── .env.example
├── mlflow.db                Local generated tracking metadata
└── models/                  Local generated exported model
```

## Working with the Results

> **Local DVC remote limitation:** the configured DVC remote points to local storage, so collaborators outside this machine cannot use `dvc pull` to retrieve datasets stored only there. The default January 2024 dataset is committed to Git and does not require the remote; use a shared DVC remote, such as SSH or object storage, to share the other DVC-managed datasets.

> **GitHub Actions scope:** the workflows run Ruff, unit tests, and the January 2024 training pipeline. The training job records metrics but does not automatically gate on metric deterioration. It uses the Git-committed dataset and does not pull from the local DVC remote.

1. Use the January 2024 dataset committed in `data/`; the training script verifies its DVC hash. For another dataset tracked only by DVC, run `uv run dvc pull` first.
2. Start MLflow and run the training script.
3. Compare RMSE values in the MLflow UI.
4. Confirm the selected model under the `production` alias.
5. Export the model for the container.
6. Start Docker Compose.
7. Send sample prediction requests.
8. Inspect Prometheus, Grafana, and the Evidently report.
