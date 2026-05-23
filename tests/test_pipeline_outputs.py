from pathlib import Path

import pandas as pd

from src.api.app import get_recommendations, get_segment
from src.config import DATA_PROCESSED, MODELS_DIR, REPORTS_DIR


def test_core_artifacts_exist() -> None:
    expected = [
        DATA_PROCESSED / "customer_features.csv",
        DATA_PROCESSED / "customer_segments.csv",
        DATA_PROCESSED / "product_recommendation_index.csv",
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "kmeans.joblib",
        MODELS_DIR / "knn.joblib",
        REPORTS_DIR / "02_eda_data_understanding.md",
        REPORTS_DIR / "05_modeling_clustering.md",
        REPORTS_DIR / "06_recommendation.md",
    ]
    missing = [str(path) for path in expected if not Path(path).exists()]
    assert not missing


def test_customer_features_key_and_segments() -> None:
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    assert features["customer_unique_id"].is_unique
    assert segments["customer_unique_id"].is_unique
    assert len(features) == len(segments)
    assert segments["cluster_id"].nunique() >= 3


def test_api_segment_and_recommendation_contracts() -> None:
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    customer_id = segments["customer_unique_id"].iloc[0]

    segment_payload = get_segment(customer_id)
    assert {"customer_unique_id", "cluster_id", "segment_label"} <= set(segment_payload)

    payload = get_recommendations(customer_id, top_n=5)
    assert payload["customer_unique_id"] == customer_id
    assert isinstance(payload["recommendations"], list)
    assert len(payload["recommendations"]) <= 5
