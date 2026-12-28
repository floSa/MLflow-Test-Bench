"""Active le greffon pytest de MLflow : une session de tests = un run d'évaluation."""

import os

os.environ.setdefault("MLFLOW_GENAI_EVAL_MAX_WORKERS", "1")
os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "genai-tests")

pytest_plugins = ["mlflow.pytest.plugin"]
