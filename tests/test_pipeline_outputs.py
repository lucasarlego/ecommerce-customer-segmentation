from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.api.app import (
    _training_jobs,
    _training_lock,
    get_recommendations,
    get_segment,
    get_segment_recommendations,
    get_segments,
    get_training_status,
    list_training_jobs,
    trigger_training,
)
from src.config import DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR


# ---------------------------------------------------------------------------
# Helpers e markers
# ---------------------------------------------------------------------------

def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


_needs_processed_data = pytest.mark.skipif(
    not (DATA_PROCESSED / "customer_features.csv").exists(),
    reason="Dados processados ausentes — execute 'make run' para gerar o pipeline completo",
)


# ---------------------------------------------------------------------------
# Fase 1 (original) — Artefatos core
# ---------------------------------------------------------------------------

@_needs_processed_data
def test_core_artifacts_exist() -> None:
    expected = [
        DATA_PROCESSED / "customer_features.csv",
        DATA_PROCESSED / "customer_segments.csv",
        DATA_PROCESSED / "product_recommendation_index.csv",
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "kmeans.joblib",
        MODELS_DIR / "knn.joblib",
        REPORTS_PHASES_DIR / "02_eda_data_understanding.md",
        REPORTS_PHASES_DIR / "05_modeling_clustering.md",
        REPORTS_PHASES_DIR / "06_recommendation.md",
    ]
    missing = [str(path) for path in expected if not Path(path).exists()]
    assert not missing, f"Artefatos ausentes: {missing}"


@_needs_processed_data
def test_customer_features_key_and_segments() -> None:
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    assert features["customer_unique_id"].is_unique
    assert segments["customer_unique_id"].is_unique
    assert len(features) == len(segments)
    assert segments["cluster_id"].nunique() >= 3


@_needs_processed_data
def test_api_segment_and_recommendation_contracts() -> None:
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    customer_id = segments["customer_unique_id"].iloc[0]

    segment_payload = get_segment(customer_id)
    assert {"customer_unique_id", "cluster_id", "segment_label"} <= set(segment_payload)

    payload = get_recommendations(customer_id, top_n=5)
    assert payload["customer_unique_id"] == customer_id
    assert isinstance(payload["recommendations"], list)
    assert len(payload["recommendations"]) <= 5


# ---------------------------------------------------------------------------
# Fase 2 — Data Understanding (EDA)
# ---------------------------------------------------------------------------

def test_eda_customer_recurrence_crisis() -> None:
    """Mais de 95% dos clientes devem ter apenas 1 pedido (característica do Olist)."""
    metrics = _load_json(REPORTS_METRICS_DIR / "eda_metrics.json")
    one_order_share = metrics["one_order_customer_share"]
    assert one_order_share > 0.95, (
        f"Proporção de clientes com 1 pedido ({one_order_share:.4f}) abaixo do esperado (>0.95)"
    )


def test_eda_delivery_rate_above_threshold() -> None:
    """Taxa de entrega deve ser superior a 90%."""
    metrics = _load_json(REPORTS_METRICS_DIR / "eda_metrics.json")
    delivered_share = metrics["delivered_share"]
    assert delivered_share > 0.90, (
        f"Taxa de entrega ({delivered_share:.4f}) abaixo de 90%"
    )


def test_eda_figures_generated() -> None:
    """Os 8 gráficos de EDA devem existir em reports/figures/."""
    expected_figures = [
        "order_status.png",
        "customers_by_state.png",
        "orders_by_month.png",
        "top_categories.png",
        "payment_types.png",
        "review_scores.png",
        "price_distribution.png",
        "freight_distribution.png",
    ]
    missing = [f for f in expected_figures if not (FIGURES_DIR / f).exists()]
    assert not missing, f"Figuras de EDA ausentes: {missing}"


def test_eda_date_range_consistent() -> None:
    """Período do dataset deve estar dentro dos limites esperados (2016–2018)."""
    metrics = _load_json(REPORTS_METRICS_DIR / "eda_metrics.json")
    assert metrics["date_min"].startswith("2016"), "Data mínima inesperada"
    assert metrics["date_max"].startswith("2018"), "Data máxima inesperada"


# ---------------------------------------------------------------------------
# Fase 3 — Data Preparation
# ---------------------------------------------------------------------------

@_needs_processed_data
def test_data_prep_customer_unique_id_coverage() -> None:
    """Nenhum customer_unique_id ausente no dataset analítico."""
    metrics = _load_json(REPORTS_METRICS_DIR / "data_preparation_metrics.json")
    assert metrics["missing_customer_unique_id"] == 0, (
        "Há customer_unique_id ausentes no dataset analítico"
    )


def test_data_prep_delivered_customers_positive() -> None:
    """O dataset de features deve ter pelo menos 80.000 clientes entregues."""
    metrics = _load_json(REPORTS_METRICS_DIR / "data_preparation_metrics.json")
    assert metrics["delivered_unique_customers"] >= 80_000, (
        f"Apenas {metrics['delivered_unique_customers']} clientes entregues — muito abaixo do esperado"
    )


def test_data_prep_feature_count() -> None:
    """O dataset de features deve ter pelo menos 25 colunas numéricas."""
    metrics = _load_json(REPORTS_METRICS_DIR / "feature_metrics.json")
    assert metrics["numeric_features"] >= 25, (
        f"Apenas {metrics['numeric_features']} features — esperado ao menos 25"
    )


# ---------------------------------------------------------------------------
# Fase 4 — Modeling: Clustering
# ---------------------------------------------------------------------------

def test_clustering_silhouette_positive() -> None:
    """Silhouette Score do melhor modelo deve ser positivo."""
    metrics = _load_json(REPORTS_METRICS_DIR / "clustering_metrics.json")
    silhouette = metrics["best_silhouette_score"]
    assert silhouette > 0, f"Silhouette negativo ({silhouette:.4f}) — clusters sem separação"


def test_clustering_artifacts_complete() -> None:
    """Todos os 5 artefatos de modelo devem existir."""
    required = [
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "kmeans.joblib",
        MODELS_DIR / "feature_columns.joblib",
        MODELS_DIR / "segment_labels.joblib",
        MODELS_DIR / "customer_feature_matrix_scaled.npy",
    ]
    missing = [str(p) for p in required if not p.exists()]
    assert not missing, f"Artefatos de clustering ausentes: {missing}"


@_needs_processed_data
def test_clustering_segment_balance() -> None:
    """Nenhum cluster deve concentrar mais de 70% dos clientes."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    cluster_shares = segments["cluster_id"].value_counts(normalize=True)
    dominant_share = cluster_shares.max()
    assert dominant_share <= 0.70, (
        f"Cluster dominante com {dominant_share:.1%} dos clientes — segmentação muito desbalanceada"
    )


@_needs_processed_data
def test_clustering_minimum_segments() -> None:
    """Deve haver ao menos 4 segmentos distintos com rótulo único."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    n_labels = segments["segment_label"].nunique()
    assert n_labels >= 4, f"Apenas {n_labels} rótulos distintos — segmentação insuficiente"


def test_clustering_mlflow_runs_recorded() -> None:
    """Pelo menos 5 runs de clustering devem ter sido registradas no MLflow."""
    metrics = _load_json(REPORTS_METRICS_DIR / "clustering_metrics.json")
    runs = metrics.get("mlflow_successful_runs", 0)
    assert runs >= 5, f"Apenas {runs} runs MLflow registradas — esperado ≥5"


# ---------------------------------------------------------------------------
# Fase 5 — Evaluation: Recommendation
# ---------------------------------------------------------------------------

def test_recommendation_hit_rate_baseline() -> None:
    """Hit Rate@10 deve ser ao menos 2% (mínimo realista: 96.88% dos clientes têm 1 pedido)."""
    metrics = _load_json(REPORTS_METRICS_DIR / "recommendation_metrics.json")
    hit_rate = metrics["hit_rate_at_10"]
    assert hit_rate >= 0.02, (
        f"Hit Rate@10 ({hit_rate:.4f}) abaixo do mínimo aceitável (0.02)"
    )


def test_recommendation_eligible_customers_count() -> None:
    """Deve haver ao menos 2.000 clientes elegíveis para validação offline."""
    metrics = _load_json(REPORTS_METRICS_DIR / "recommendation_metrics.json")
    eligible = metrics["eligible_customers"]
    assert eligible >= 2_000, f"Apenas {eligible} clientes elegíveis para validação"


@_needs_processed_data
def test_recommendation_index_exists_and_has_rows() -> None:
    """O índice de recomendação por cluster deve existir e ter dados."""
    index_path = DATA_PROCESSED / "product_recommendation_index.csv"
    assert index_path.exists(), "product_recommendation_index.csv ausente"
    df = pd.read_csv(index_path)
    assert len(df) > 0, "Índice de recomendação está vazio"
    assert "cluster_id" in df.columns, "Coluna 'cluster_id' ausente no índice"


# ---------------------------------------------------------------------------
# Fase 6 — Deployment: API
# ---------------------------------------------------------------------------

@_needs_processed_data
def test_api_cold_start_returns_recommendations() -> None:
    """Um cliente inexistente deve retornar fallback (lista não vazia) via cold-start."""
    payload = get_recommendations("cliente_inexistente_xyz_123", top_n=5)
    assert payload["customer_unique_id"] == "cliente_inexistente_xyz_123"
    assert isinstance(payload["recommendations"], list)
    assert len(payload["recommendations"]) > 0, (
        "Cold-start retornou lista vazia — fallback não está funcionando"
    )


def test_api_health_endpoint() -> None:
    """Endpoint de health deve retornar status ok."""
    from src.api.app import health
    result = health()
    assert result == {"status": "ok"}


@_needs_processed_data
def test_api_segment_404_for_unknown_customer() -> None:
    """Clientes inexistentes em /segment devem retornar HTTP 404."""
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        get_segment("cliente_que_nao_existe_xyz")
    assert exc_info.value.status_code == 404


@_needs_processed_data
def test_api_recommendation_respects_top_n() -> None:
    """Recomendações devem respeitar o limite top_n solicitado."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    customer_id = segments["customer_unique_id"].iloc[0]
    for top_n in [1, 3, 10]:
        payload = get_recommendations(customer_id, top_n=top_n)
        assert len(payload["recommendations"]) <= top_n, (
            f"Recebeu {len(payload['recommendations'])} recomendações mas solicitou top_n={top_n}"
        )


# ---------------------------------------------------------------------------
# Fase 6 — Novos endpoints: GET /segments
# ---------------------------------------------------------------------------

@_needs_processed_data
def test_api_segments_returns_all_clusters() -> None:
    """GET /segments deve listar todos os clusters com ao menos 4 segmentos."""
    result = get_segments()
    assert isinstance(result, list), "Resposta de /segments não é uma lista"
    assert len(result) >= 4, f"Apenas {len(result)} segmentos retornados — esperado ≥ 4"


@_needs_processed_data
def test_api_segments_structure() -> None:
    """Cada item de /segments deve ter cluster_id, segment_label e customer_count."""
    result = get_segments()
    required_keys = {"cluster_id", "segment_label", "customer_count"}
    for item in result:
        missing = required_keys - set(item.keys())
        assert not missing, f"Campos ausentes em /segments: {missing}"
        assert item["customer_count"] > 0, f"Segmento {item['cluster_id']} sem clientes"


# ---------------------------------------------------------------------------
# Fase 6 — Novos endpoints: GET /recommend/segment/{cluster_id}
# ---------------------------------------------------------------------------

@_needs_processed_data
def test_api_segment_recommendations_valid_cluster() -> None:
    """GET /recommend/segment/{cluster_id} com cluster válido deve retornar recomendações."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    valid_cluster_id = int(segments["cluster_id"].iloc[0])
    payload = get_segment_recommendations(cluster_id=valid_cluster_id, top_n=5)
    assert "cluster_id" in payload
    assert "recommendations" in payload
    assert isinstance(payload["recommendations"], list)
    assert len(payload["recommendations"]) > 0, "Lista de recomendações de segmento está vazia"


@_needs_processed_data
def test_api_segment_recommendations_has_product_name() -> None:
    """Cada recomendação de segmento deve ter product_id e product_name."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    valid_cluster_id = int(segments["cluster_id"].iloc[0])
    payload = get_segment_recommendations(cluster_id=valid_cluster_id, top_n=5)
    for rec in payload["recommendations"]:
        assert "product_id" in rec, "Campo product_id ausente na recomendação de segmento"
        assert "product_name" in rec, "Campo product_name ausente na recomendação de segmento"


@_needs_processed_data
def test_api_segment_recommendations_invalid_cluster_returns_404() -> None:
    """GET /recommend/segment com cluster_id inválido deve retornar 404."""
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        get_segment_recommendations(cluster_id=9999, top_n=5)
    assert exc_info.value.status_code == 404


@_needs_processed_data
def test_api_segment_recommendations_respects_top_n() -> None:
    """GET /recommend/segment deve respeitar o parâmetro top_n."""
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    valid_cluster_id = int(segments["cluster_id"].iloc[0])
    for top_n in [1, 3, 5]:
        payload = get_segment_recommendations(cluster_id=valid_cluster_id, top_n=top_n)
        assert len(payload["recommendations"]) <= top_n, (
            f"Segmento retornou {len(payload['recommendations'])} itens para top_n={top_n}"
        )


# ---------------------------------------------------------------------------
# Fase 6 — Novos endpoints: POST /train e GET /train
# ---------------------------------------------------------------------------

def test_api_train_submit_returns_job_id() -> None:
    """POST /train deve retornar imediatamente com job_id e status running."""
    from fastapi import BackgroundTasks
    try:
        response = trigger_training(BackgroundTasks())
        assert response.status == "running"
        assert len(response.job_id) > 0, "job_id vazio na resposta de /train"
        assert response.started_at, "started_at ausente na resposta de /train"
    finally:
        if _training_lock.locked():
            _training_lock.release()
        _training_jobs.clear()


def test_api_train_conflict_returns_409() -> None:
    """Segundo POST /train enquanto um está em andamento deve retornar 409."""
    from fastapi import BackgroundTasks, HTTPException
    _training_lock.acquire(blocking=False)
    try:
        with pytest.raises(HTTPException) as exc_info:
            trigger_training(BackgroundTasks())
        assert exc_info.value.status_code == 409
    finally:
        if _training_lock.locked():
            _training_lock.release()


def test_api_train_status_unknown_job_returns_404() -> None:
    """GET /train/status com job_id inexistente deve retornar 404."""
    from fastapi import HTTPException
    with pytest.raises(HTTPException) as exc_info:
        get_training_status("job-id-que-nao-existe-xyz")
    assert exc_info.value.status_code == 404


def test_api_train_status_running_job() -> None:
    """GET /train/status com job válido deve retornar status e campos obrigatórios."""
    from fastapi import BackgroundTasks
    try:
        submitted = trigger_training(BackgroundTasks())
        status = get_training_status(submitted.job_id)
        assert status.job_id == submitted.job_id
        assert status.status in {"running", "completed", "failed"}
        assert status.started_at
    finally:
        if _training_lock.locked():
            _training_lock.release()
        _training_jobs.clear()


def test_api_train_list_is_list() -> None:
    """GET /train deve retornar uma lista (vazia ou com jobs)."""
    result = list_training_jobs()
    assert isinstance(result, list)


def test_api_train_list_includes_submitted_job() -> None:
    """Após POST /train, GET /train deve incluir o job submetido."""
    from fastapi import BackgroundTasks
    try:
        submitted = trigger_training(BackgroundTasks())
        jobs = list_training_jobs()
        job_ids = [j.job_id for j in jobs]
        assert submitted.job_id in job_ids, (
            f"Job {submitted.job_id} não apareceu em GET /train"
        )
    finally:
        if _training_lock.locked():
            _training_lock.release()
        _training_jobs.clear()
