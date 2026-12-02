# MLOps Project

Use this repository as a **template** for your MLOps project. You will turn a notebook-based taxi trip-duration model into a reproducible MLOps workflow. You version training data with DVC, track runs with MLflow, automate training with GitHub Actions, serve predictions through an API, and monitor the system with Evidently, Prometheus, and Grafana.

The training notebook is included so you can start from the model used in the monitoring lesson. Keep your project small and use pull requests in your own repository to track your work, even when working alone.

## Learning Objectives

By the end of this repository, you should be able to:

- Convert notebook experimentation into reusable training code.
- Automate retraining with GitHub Actions.
- Version training data and model artifacts with DVC and MLflow.
- Serve a trained model through an API.
- Monitor model behavior, data quality and operational metrics with an observability stack.

## Learning Path

| File / Folder | Description |
|---|---|
| [**Project Description**](project-description.md) | Assignment brief, deliverables, and suggested milestones. |
| [**01 - Train an ML Model**](01-train-ml-model.ipynb) | Supplied taxi training notebook to refactor into reusable Python code. |

### Additional Folders and Files

| File / Folder | Description |
|---|---|
| [**assets**](assets/) | Visual aids referenced in the repository. |
| [**solution/README.md**](solution/README.md) | Optional reference workflow using Iris, DVC, MLflow, FastAPI, and monitoring. |
| [**solution/src**](solution/src/) | Data preparation, training, API, and report scripts for the reference solution. |
| [**solution/monitoring**](solution/monitoring/) | Prometheus configuration and provisioned Grafana dashboard. |
| [**solution/docker-compose.yaml**](solution/docker-compose.yaml) | The three-service reference stack. |
| [**.github/workflows/reference-solution.yaml**](.github/workflows/reference-solution.yaml) | Existing workflow that validates the reference pipeline and API. |
| [**pyproject.toml**](pyproject.toml) | Project configuration and dependencies. |
| [**uv.lock**](uv.lock) | Dependency lock file shared by the notebook and reference solution. |

The starter notebook comes from [mle-monitoring-in-ml](https://github.com/neuefische/mle-monitoring-in-ml/blob/2a805a98f7d6cf2266b291c0984c98f93bc6d9d3/01-train-ml-model.ipynb). The Iris solution illustrates the operational workflow; it is not a replacement for refactoring your taxi model.

## Project Flow

```mermaid
flowchart TD
    A["Training data"] --> B["DVC versioning"]
    B --> C["GitHub Actions training job"]
    C --> D["MLflow run tracking"]
    C --> E["Trained model artifact"]
    E --> F["Prediction API"]
    F --> G["Prometheus metrics"]
    F --> H["Evidently monitoring"]
    G --> I["Grafana dashboards"]
    H --> J["HTML drift report"]
```

## Local Data Services

The notebook uses a local MLflow SQLite tracking store. The taxi API monitoring
stack runs locally through Docker Compose:

| Service | Local URL |
|---|---|
| Notebook MLflow UI (when started) | <http://127.0.0.1:5000> |
| Taxi prediction API / Swagger UI | <http://127.0.0.1:8000/docs> |
| Prometheus targets | <http://127.0.0.1:9090/targets> |
| Grafana dashboard | <http://127.0.0.1:3000/d/taxi-api-monitoring/taxi-api-monitoring> |

Grafana's initial local login is `admin` / `admin`. These services and default
credentials are for local learning, not public deployment. The optional Iris
reference stack is documented in [solution/README.md](solution/README.md).

## Prerequisites

- **Docker Desktop**: required for the taxi monitoring stack, the optional reference solution, and for validating a containerized project. Follow the [installation instructions](https://docs.docker.com/get-docker/) if you do not have it yet. Make sure it is **installed and running** before starting the containers.

## Setup

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) 0.13.5 or newer
and Python 3.13.17 or a newer 3.13 patch release, as defined in
[`.python-version`](.python-version).

The command examples use Bash. On Windows, run them in Git Bash or WSL.

> [!NOTE]
> Throughout these steps, text in angle brackets like `<repo-name>` is a **placeholder**. Replace it, including the `< >` brackets, with your own value. For example, `cd <repo-name>` becomes `cd mle-mlops-project`.

### 1. Use This Repository as a Template

Click **Use this template** on GitHub.

When creating the repository:

- Set yourself as the **Owner**
- Choose a repository name
- Disable **Include all branches**
- Click **Create repository**

> [!IMPORTANT]
> If you are working in pairs or groups, only **one person** should complete this step.

---

### 2. Add Collaborators (Pairs/Groups Only)

If working with teammates:

1. Open the repository on GitHub
2. Go to **Settings → Collaborators**
3. Add your teammates as collaborators
4. Share the repository link with your team

Teammates should accept the invitation before continuing.

---

### 3. Clone the Repository

Copy the SSH URL from the **Code** button on GitHub, then run:

```bash
git clone <copied-ssh-url>
```

The copied SSH URL will look like `git@github.com:<your-username>/<repo-name>.git`.

---

### 4. Move into the Project Folder and Install Dependencies

This project uses Python 3.13. The command below installs all dependencies and creates a virtual environment in `.venv/`.

```bash
cd <repo-name>
uv sync
```

The notebook and `solution/` share this environment. Do not create another environment inside `solution/`.

---

### 5. Create the Environment File

Copy the template once:

```bash
cp .env.example .env
```

Keep the default local tracking URI for the taxi notebook. The Iris reference solution manages its own tracking store in `solution/mlflow.db`.

> [!CAUTION]
> Never commit `.env`. It is git-ignored because environment files often hold secrets. Only `.env.example`, with placeholder or default values, belongs in the repository.

---

### 6. Open the Repository in VS Code

> [!NOTE]
> Make sure you open VS Code from the project root so it automatically detects the environment created by `uv sync`.

Launch VS Code in the project root folder:

```bash
code .
```

Then open [01-train-ml-model.ipynb](01-train-ml-model.ipynb) and select the Python environment created by `uv sync` as the kernel.

Run the notebook from the project root. Python commands use `uv run`, so the environment is selected automatically; no manual activation is needed.

## References & Further Reading

- [DVC Pipelines](https://dvc.org/doc/user-guide/pipelines): Version training inputs and reproduce dependent stages.
- [MLflow Model Registry Workflows](https://mlflow.org/docs/latest/ml/model-registry/workflow/): Register models, manage versions, and assign aliases.
- [Evidently Reports](https://docs.evidentlyai.com/docs/library/report): Compare reference and current datasets and export reports.
- [Prometheus Overview](https://prometheus.io/docs/introduction/overview/): Understand metric scraping, time series, and PromQL queries.
- [Grafana Provisioning](https://grafana.com/docs/grafana/latest/administration/provisioning/): Load data sources and dashboards from version-controlled files.


# Quick Notes while working

- Start the MLflow UI from the repository root:

  ```bash
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```

- Version training data with DVC:

  Initialize DVC only if the repository root does not already contain `.dvc/`:

  ```bash
  uv run dvc init
  ```

  From the repository root, add the dataset and configure the local remote once:

  ```bash
  uv run dvc add data/green_tripdata_2024-01.parquet
  mkdir -p ../dvc-local-remote
  uv run dvc remote add -d localremote ../dvc-local-remote
  git add .dvc/config data/green_tripdata_2024-01.parquet.dvc
  git commit -m "Track training data with DVC"
  uv run dvc push
  ```

  Skip `dvc remote add` if `localremote` is already configured. The local DVC
  remote stores the data objects. Restore a missing tracked
  dataset with:

  ```bash
  uv run dvc pull
  ```

- Train the model:

  ```bash
  uv run python src/train.py
  ```

  Training verifies the dataset against its matching `.dvc` file, logs the DVC
  hash type and hash as MLflow parameters, and records the dataset and metadata
  paths as run tags. If the dataset is missing, training runs `dvc pull` for
  its `.dvc` file first; this requires the configured DVC remote to be available.
  Track any other selected month with `uv run dvc add
  data/<color>_tripdata_<year>-<month>.parquet` and commit its `.dvc` file before
  training.

- Lint the training code with Ruff:

  ```bash
  uv run ruff check src tests
  ```

  This check also runs in GitHub Actions for pushes and pull requests that
  change the training code, tests, or their project configuration.

- Run the training script tests:

  ```bash
  uv run python -m unittest discover -s tests -v
  ```

  These tests use synthetic data to check preprocessing and model training, so
  they do not require a DVC remote or an MLflow tracking server. The same
  command can be used in GitHub Actions.

### Serve predictions

The FastAPI application loads the model currently assigned the `production`
alias in the local MLflow registry. Start it from the repository root after
training. This runs the API directly on the host. Stop the Compose stack with
`docker compose down` first if it is already using port `8000`.

```bash
uv run uvicorn src.api:app --reload --port 8000
```

Open <http://127.0.0.1:8000/docs> for the interactive API documentation, or
send a prediction request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 1, "DOLocationID": 2, "trip_distance": 3.0}'
```

The response contains the predicted `trip_duration_minutes`. This is for
historical replay: `trip_distance` is the taximeter distance measured during
the trip, not an estimate available at pickup.

### Run the API in a container

The local MLflow registry stores artifact paths that are specific to the host
machine. Before building the API image, export the model assigned to the
`production` alias to a portable file:

Start Docker Desktop first. Stop a locally running API if it is already using
port `8000`.

```bash
uv run python src/export_model.py
docker compose up --build -d api
```

The exported file is kept in the ignored `models/` directory and copied into
the image. The container loads that snapshot using `MODEL_PATH`; the MLflow
database and host-specific artifact paths are not needed inside the container.
After a new model is promoted, run the export command and rebuild the image to
update the container's model.

Check the container and API:

```bash
docker compose ps
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/metrics
```

View startup output with `docker compose logs -f api`.

### Run Prometheus in a container

The Prometheus configuration at
[monitoring/prometheus.yaml](monitoring/prometheus.yaml) targets `api:8000`.
Here, `api` is the Compose service name, so Prometheus can reach the API over
the private Compose network. Start Prometheus from the repository root:

```bash
docker compose up -d prometheus
```

Check <http://127.0.0.1:9090/targets> and confirm that `taxi-api` is **UP**.
Prometheus data is retained in the named `prometheus-data` volume when the
containers are stopped. Send a sample prediction to populate the metrics:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"PULocationID": 1, "DOLocationID": 2, "trip_distance": 3.0}'
```

### Monitor API requests

The API exposes Prometheus-compatible metrics at
<http://127.0.0.1:8000/metrics>:

```bash
curl http://127.0.0.1:8000/metrics
```

The API must be running, either directly on the host or in its Compose
container.

Each successful prediction increments
`taxi_api_prediction_requests_total` and is included in
`taxi_api_prediction_latency_seconds`. Invalid requests are rejected by the
request schema and do not increment the successful prediction metrics.

The scrape settings are in [monitoring/prometheus.yaml](monitoring/prometheus.yaml).
They tell Prometheus to request the API's `/metrics` endpoint at `api:8000`
every five seconds from inside the Compose network. The host can still access
the API at <http://127.0.0.1:8000/metrics>.

### Run Grafana in a container

Grafana and its Prometheus data source and taxi dashboard are provisioned from
the files in `monitoring/grafana/`. Start Grafana from the repository root:

```bash
docker compose up -d grafana
```

Open <http://127.0.0.1:3000> and sign in with `admin` / `admin` on first start;
Grafana will request a new password. The **Taxi API** folder contains the
[provisioned dashboard](monitoring/taxi-api-dashboard.json), with panels for
successful predictions, request rate, and p95 prediction latency. It is also
available directly at
<http://127.0.0.1:3000/d/taxi-api-monitoring/taxi-api-monitoring>. The Prometheus
data source is configured to use `http://prometheus:9090` on the Compose network.

Stop the complete monitoring stack with:

```bash
docker compose down
```

The named Prometheus and Grafana volumes are preserved by this command.

### Monitor input data drift with Evidently

The API appends the three validated input features from each successful
prediction to `monitoring/requests.csv`. Docker Compose mounts `monitoring/` into
the API container so the request log can be read from the host. The generated
CSV and report are ignored by Git.

The Evidently report compares those requests with the DVC-verified January
2024 Green Taxi reference data after the same preprocessing used for training.
Only input data is compared: the API has no ground-truth trip durations, so this
report does not measure model accuracy.

Rebuild and start the stack after enabling request logging, then send a batch
and generate the report:

```bash
uv run python src/export_model.py
docker compose up --build -d
uv run python src/send_sample_requests.py --count 20
uv run python -m src.generate_evidently_report
```

Open `monitoring/reports/taxi_data_drift_report.html` in a browser. The report
is a static snapshot; run the report command again after sending more requests.
At least five valid requests are required for this demonstration, which is not
a statistical reliability threshold.

To demonstrate a shifted input batch, clear the local request history first,
then send shifted requests and regenerate the report:

```bash
rm -f monitoring/requests.csv
uv run python src/send_sample_requests.py --count 20 --shifted
uv run python -m src.generate_evidently_report
```

The `--shifted` option multiplies sampled `trip_distance` values by three. This
simulates input drift for the report; it does not represent ground-truth model
degradation. `trip_distance` is still the taximeter distance measured during a
completed trip, not an estimate available at pickup.
