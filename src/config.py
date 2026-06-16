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

_default_mlruns = str(REPORTS_DIR / "mlruns")
MLFLOW_TRACKING_URI: str = os.getenv("MLFLOW_TRACKING_URI", _default_mlruns)

RANDOM_STATE = 42
TOP_N_CATEGORIES = 20
REFERENCE_DATE_BUFFER_DAYS = 1


def ensure_project_dirs() -> None:
    for path in (DATA_PROCESSED, MODELS_DIR, REPORTS_DIR, FIGURES_DIR):
        path.mkdir(parents=True, exist_ok=True)
