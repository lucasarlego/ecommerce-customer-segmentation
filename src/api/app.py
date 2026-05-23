from __future__ import annotations

import pandas as pd
from fastapi import FastAPI, HTTPException, Query

from src.config import DATA_PROCESSED
from src.models.recommender import recommend_for_customer


app = FastAPI(title="Olist Customer Segmentation API", version="0.1.0")


def _segments() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "customer_segments.csv")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/segment/{customer_unique_id}")
def get_segment(customer_unique_id: str) -> dict[str, object]:
    segments = _segments()
    row = segments[segments["customer_unique_id"].eq(customer_unique_id)]
    if row.empty:
        raise HTTPException(status_code=404, detail="customer_unique_id not found")
    record = row.iloc[0]
    return {
        "customer_unique_id": customer_unique_id,
        "cluster_id": int(record["cluster_id"]),
        "segment_label": str(record["segment_label"]),
    }


@app.get("/recommend/{customer_unique_id}")
def get_recommendations(
    customer_unique_id: str,
    top_n: int = Query(default=10, ge=1, le=50),
) -> dict[str, object]:
    recommendations = recommend_for_customer(customer_unique_id, top_n=top_n)
    return {
        "customer_unique_id": customer_unique_id,
        "recommendations": recommendations,
    }
