"""Shared MLflow defaults for training, model export, and the API.

Each value can be overridden with the environment variable of the same name
(see .env.example).
"""

DEFAULT_TRACKING_URI = "sqlite:///mlflow.db"
REGISTERED_MODEL_NAME = "green-taxi-ride-duration"
MODEL_ALIAS = "production"
