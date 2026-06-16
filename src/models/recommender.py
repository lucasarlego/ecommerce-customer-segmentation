from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from src.config import DATA_PROCESSED, MODELS_DIR, RANDOM_STATE, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR, ensure_project_dirs


def _load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    analytical = pd.read_csv(DATA_PROCESSED / "olist_analytical_dataset.csv")
    analytical = analytical[analytical["is_delivered"].astype(str).str.lower().isin(["true", "1"])]
    x_scaled = np.load(MODELS_DIR / "customer_feature_matrix_scaled.npy")
    return features, segments, analytical, x_scaled


def _build_product_index(analytical: pd.DataFrame, segments: pd.DataFrame) -> pd.DataFrame:
    customer_segments = segments[["customer_unique_id", "cluster_id"]]
    purchases = analytical.merge(customer_segments, on="customer_unique_id", how="left")
    index = (
        purchases.groupby(["cluster_id", "product_id", "product_category_name_english"], dropna=False)
        .agg(
            purchase_count=("order_id", "nunique"),
            item_count=("order_item_id", "count"),
            gross_value=("gross_item_value", "sum"),
        )
        .reset_index()
    )
    index["popularity_score"] = index.groupby("cluster_id")["purchase_count"].rank(
        method="dense", ascending=False
    )
    return index.sort_values(["cluster_id", "purchase_count", "gross_value"], ascending=[True, False, False])


def train_recommender() -> dict[str, object]:
    ensure_project_dirs()
    features, segments, analytical, x_scaled = _load_inputs()
    n_neighbors = min(250, len(features))
    knn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    knn.fit(x_scaled)

    product_index = _build_product_index(analytical, segments)
    product_index.to_csv(DATA_PROCESSED / "product_recommendation_index.csv", index=False)
    joblib.dump(knn, MODELS_DIR / "knn.joblib")

    metrics = evaluate_recommender(features, segments, analytical, x_scaled, knn, top_n=10)
    (REPORTS_METRICS_DIR / "recommendation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_recommendation_report(metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


def recommend_for_customer(
    customer_unique_id: str,
    top_n: int = 10,
    max_neighbors: int = 200,
    known_products: set[str] | None = None,
) -> list[dict[str, object]]:
    features, segments, analytical, x_scaled = _load_inputs()
    knn: NearestNeighbors = joblib.load(MODELS_DIR / "knn.joblib")
    customer_ids = features["customer_unique_id"].tolist()
    id_to_pos = {customer_id: pos for pos, customer_id in enumerate(customer_ids)}

    if customer_unique_id not in id_to_pos:
        product_index = pd.read_csv(DATA_PROCESSED / "product_recommendation_index.csv")
        return (
            product_index.groupby(["product_id", "product_category_name_english"], as_index=False)
            .agg(score=("purchase_count", "sum"))
            .sort_values("score", ascending=False)
            .head(top_n)
            .to_dict(orient="records")
        )

    target_pos = id_to_pos[customer_unique_id]
    target_cluster = int(segments.loc[segments["customer_unique_id"].eq(customer_unique_id), "cluster_id"].iloc[0])
    distances, indices = knn.kneighbors(x_scaled[target_pos].reshape(1, -1), n_neighbors=min(max_neighbors, len(features)))
    neighbor_rows = []
    for distance, idx in zip(distances[0], indices[0]):
        neighbor_id = customer_ids[int(idx)]
        if neighbor_id == customer_unique_id:
            continue
        neighbor_cluster = int(segments.loc[segments["customer_unique_id"].eq(neighbor_id), "cluster_id"].iloc[0])
        if neighbor_cluster == target_cluster:
            neighbor_rows.append((neighbor_id, float(1 - distance)))

    if known_products is None:
        known_products = set(
            analytical.loc[analytical["customer_unique_id"].eq(customer_unique_id), "product_id"].dropna().astype(str)
        )

    if not neighbor_rows:
        product_index = pd.read_csv(DATA_PROCESSED / "product_recommendation_index.csv")
        candidates = product_index[product_index["cluster_id"].eq(target_cluster)].copy()
        candidates = candidates[~candidates["product_id"].astype(str).isin(known_products)]
        return (
            candidates.rename(columns={"purchase_count": "score"})
            [["product_id", "product_category_name_english", "score"]]
            .head(top_n)
            .to_dict(orient="records")
        )

    neighbor_similarity = pd.DataFrame(neighbor_rows, columns=["customer_unique_id", "similarity"])
    candidate_items = analytical.merge(neighbor_similarity, on="customer_unique_id", how="inner")
    candidate_items = candidate_items[~candidate_items["product_id"].astype(str).isin(known_products)]
    scored = (
        candidate_items.groupby(["product_id", "product_category_name_english"], as_index=False)
        .agg(score=("similarity", "sum"), neighbor_purchases=("order_id", "nunique"))
        .sort_values(["score", "neighbor_purchases"], ascending=False)
        .head(top_n)
    )
    return scored.to_dict(orient="records")


def _product_display_name(row: pd.Series) -> str:
    category = str(row.get("product_category_name_english", "unknown")).replace("_", " ").title()
    weight = row.get("product_weight_g")
    length = row.get("product_length_cm")
    height = row.get("product_height_cm")
    width = row.get("product_width_cm")
    if pd.notna(weight) and pd.notna(length):
        return f"{category} · {int(weight)}g · {int(length)}×{int(width)}×{int(height)}cm"
    return f"{category} #{str(row['product_id'])[:8]}"


def recommend_for_segment(cluster_id: int, top_n: int = 10) -> list[dict[str, object]]:
    from src.config import DATA_RAW
    product_index = pd.read_csv(DATA_PROCESSED / "product_recommendation_index.csv")
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")

    valid_ids = segments["cluster_id"].unique().tolist()
    if cluster_id not in valid_ids:
        return []

    products_raw = pd.read_csv(DATA_RAW / "olist_products_dataset.csv")[
        ["product_id", "product_weight_g", "product_length_cm", "product_height_cm", "product_width_cm"]
    ]

    candidates = (
        product_index[product_index["cluster_id"].eq(cluster_id)]
        .sort_values(["purchase_count", "gross_value"], ascending=False)
        .head(top_n)
        .merge(products_raw, on="product_id", how="left")
    )
    candidates["product_name"] = candidates.apply(_product_display_name, axis=1)
    return (
        candidates[["product_id", "product_name", "purchase_count", "gross_value"]]
        .to_dict(orient="records")
    )


def list_segments() -> list[dict[str, object]]:
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    return (
        segments.groupby(["cluster_id", "segment_label"], as_index=False)
        .agg(customer_count=("customer_unique_id", "count"))
        .sort_values("cluster_id")
        .to_dict(orient="records")
    )


def _recommend_from_context(
    customer_unique_id: str,
    features: pd.DataFrame,
    segments: pd.DataFrame,
    analytical: pd.DataFrame,
    x_scaled: np.ndarray,
    knn: NearestNeighbors,
    top_n: int = 10,
    max_neighbors: int = 200,
    known_products: set[str] | None = None,
) -> list[dict[str, object]]:
    customer_ids = features["customer_unique_id"].tolist()
    id_to_pos = {customer_id: pos for pos, customer_id in enumerate(customer_ids)}
    segment_lookup = segments.set_index("customer_unique_id")["cluster_id"].to_dict()

    if customer_unique_id not in id_to_pos:
        return []

    target_pos = id_to_pos[customer_unique_id]
    target_cluster = int(segment_lookup[customer_unique_id])
    distances, indices = knn.kneighbors(x_scaled[target_pos].reshape(1, -1), n_neighbors=min(max_neighbors, len(features)))
    neighbor_rows = []
    for distance, idx in zip(distances[0], indices[0]):
        neighbor_id = customer_ids[int(idx)]
        if neighbor_id != customer_unique_id and int(segment_lookup[neighbor_id]) == target_cluster:
            neighbor_rows.append((neighbor_id, float(1 - distance)))

    if known_products is None:
        known_products = set(
            analytical.loc[analytical["customer_unique_id"].eq(customer_unique_id), "product_id"].dropna().astype(str)
        )
    if not neighbor_rows:
        return []

    neighbor_similarity = pd.DataFrame(neighbor_rows, columns=["customer_unique_id", "similarity"])
    candidate_items = analytical.merge(neighbor_similarity, on="customer_unique_id", how="inner")
    candidate_items = candidate_items[~candidate_items["product_id"].astype(str).isin(known_products)]
    return (
        candidate_items.groupby(["product_id", "product_category_name_english"], as_index=False)
        .agg(score=("similarity", "sum"), neighbor_purchases=("order_id", "nunique"))
        .sort_values(["score", "neighbor_purchases"], ascending=False)
        .head(top_n)
        .to_dict(orient="records")
    )


def evaluate_recommender(
    features: pd.DataFrame,
    segments: pd.DataFrame,
    analytical: pd.DataFrame,
    x_scaled: np.ndarray,
    knn: NearestNeighbors,
    top_n: int = 10,
    sample_size: int = 1000,
) -> dict[str, object]:
    order_dates = analytical.copy()
    order_dates["order_purchase_timestamp"] = pd.to_datetime(order_dates["order_purchase_timestamp"])
    customer_orders = order_dates.groupby("customer_unique_id")["order_id"].nunique()
    eligible = customer_orders[customer_orders >= 2].index.to_series()
    if len(eligible) == 0:
        return {"eligible_customers": 0, "evaluated_customers": 0, "precision_at_k": 0.0, "hit_rate": 0.0}

    eligible = eligible.sample(n=min(sample_size, len(eligible)), random_state=RANDOM_STATE)
    hits = 0
    precision_sum = 0.0
    evaluated = 0
    for customer_id in eligible:
        customer_rows = order_dates[order_dates["customer_unique_id"].eq(customer_id)]
        latest_order = customer_rows.sort_values("order_purchase_timestamp")["order_id"].iloc[-1]
        hidden_products = set(
            customer_rows.loc[customer_rows["order_id"].eq(latest_order), "product_id"].dropna().astype(str)
        )
        known_products = set(
            customer_rows.loc[~customer_rows["order_id"].eq(latest_order), "product_id"].dropna().astype(str)
        )
        recs = _recommend_from_context(
            customer_id,
            features,
            segments,
            analytical,
            x_scaled,
            knn,
            top_n=top_n,
            known_products=known_products,
        )
        recommended = {str(item["product_id"]) for item in recs}
        hit_count = len(recommended & hidden_products)
        hits += int(hit_count > 0)
        precision_sum += hit_count / top_n
        evaluated += 1

    return {
        "eligible_customers": int(len(customer_orders[customer_orders >= 2])),
        "evaluated_customers": int(evaluated),
        "precision_at_10": round(float(precision_sum / evaluated), 6) if evaluated else 0.0,
        "hit_rate_at_10": round(float(hits / evaluated), 6) if evaluated else 0.0,
        "top_n": top_n,
    }


def write_recommendation_report(metrics: dict[str, object]) -> None:
    report = f"""# 06 - Recommendation

## Objetivo
Recomendar produtos para clientes usando vizinhos mais similares por cosseno dentro do mesmo segmento.

## Codigo executado
`python -m src.models.recommender`

## Procedimento
- O KNN usa a matriz normalizada salva pelo clustering.
- Para cliente existente, o sistema busca vizinhos no mesmo `cluster_id`.
- Produtos ja comprados pelo cliente sao filtrados.
- O score soma a similaridade dos vizinhos que compraram o produto.
- Para cliente fora da base, o fallback retorna produtos globalmente populares.

## Validacao offline
- Estrategia: clientes com 2+ pedidos, escondendo o ultimo pedido.
- Clientes elegiveis: {metrics["eligible_customers"]}.
- Clientes avaliados: {metrics["evaluated_customers"]}.
- Precision@10: {metrics["precision_at_10"]}.
- Hit Rate@10: {metrics["hit_rate_at_10"]}.

## Interpretacao
Como a maioria dos clientes tem apenas um pedido, as metricas offline sao naturalmente baixas e devem ser lidas como validacao tecnica do ranking, nao como prova forte de preferencia individual. A abordagem ainda respeita a restricao do dataset ao recomendar a partir de clientes parecidos no mesmo segmento.

## Arquivos gerados
- `models/knn.joblib`
- `data/processed/product_recommendation_index.csv`
- `reports/recommendation_metrics.json`
"""
    (REPORTS_PHASES_DIR / "06_recommendation.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    train_recommender()
