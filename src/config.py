import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
REPORTS_PHASES_DIR = REPORTS_DIR / "phases"
REPORTS_METRICS_DIR = REPORTS_DIR / "metrics"
REPORTS_DATA_DIR = REPORTS_DIR / "data"

_default_mlflow_db = f"sqlite:///{PROJECT_ROOT / 'reports' / 'mlflow.db'}"
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", _default_mlflow_db)

RANDOM_STATE = 42
TOP_N_CATEGORIES = 20
REFERENCE_DATE_BUFFER_DAYS = 1


def ensure_project_dirs() -> None:
    for path in (DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR,
                 REPORTS_PHASES_DIR, REPORTS_METRICS_DIR, REPORTS_DATA_DIR):
        path.mkdir(parents=True, exist_ok=True)
