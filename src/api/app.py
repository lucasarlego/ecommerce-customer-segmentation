from __future__ import annotations

import threading
import uuid
from datetime import datetime
from typing import Annotated

import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, Path, Query
from pydantic import BaseModel

from src.config import DATA_PROCESSED
from src.models.recommender import list_segments, recommend_for_customer, recommend_for_segment


app = FastAPI(title="Olist Customer Segmentation API", version="0.1.0")

# ---------------------------------------------------------------------------
# Response models
# ---------------------------------------------------------------------------

class TrainResponse(BaseModel):
    job_id: str
    status: str
    message: str
    started_at: str


class TrainStatusResponse(BaseModel):
    job_id: str
    status: str
    message: str
    started_at: str
    finished_at: str | None = None
    duration_seconds: float | None = None
    metrics: dict | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Training state
# ---------------------------------------------------------------------------

_training_jobs: dict[str, dict] = {}
_training_lock = threading.Lock()


def _run_pipeline(job_id: str) -> None:
    from src.data.eda import run_eda
    from src.data.make_dataset import main as make_dataset
    from src.features.build_features import main as build_features
    from src.models.clustering import train_clustering, train_clustering_improved
    from src.models.monitoring import build_drift_report
    from src.models.recommender import train_recommender

    try:
        run_eda()
        make_dataset()
        build_features()
        clustering_metrics = train_clustering()
        improved_metrics = train_clustering_improved()
        recommendation_metrics = train_recommender()
        build_drift_report()

        _training_jobs[job_id].update({
            "status": "completed",
            "message": "Pipeline concluído com sucesso.",
            "finished_at": datetime.now().isoformat(),
            "duration_seconds": round(
                (datetime.fromisoformat(datetime.now().isoformat()) -
                 datetime.fromisoformat(_training_jobs[job_id]["started_at"])).total_seconds(), 1
            ),
            "metrics": {
                "clustering": {
                    "best_k": clustering_metrics.get("best_k"),
                    "silhouette": clustering_metrics.get("best_silhouette_score"),
                },
                "clustering_improved": {
                    "best_k": improved_metrics.get("best_k"),
                    "silhouette": improved_metrics.get("best_silhouette_score"),
                    "improved_vs_baseline": improved_metrics.get("improved_vs_baseline"),
                },
                "recommendation": {
                    "hit_rate_at_10": recommendation_metrics.get("hit_rate_at_10"),
                    "precision_at_10": recommendation_metrics.get("precision_at_10"),
                },
            },
        })
    except Exception as exc:
        _training_jobs[job_id].update({
            "status": "failed",
            "message": "Pipeline falhou. Verifique o campo `error` para detalhes.",
            "finished_at": datetime.now().isoformat(),
            "error": f"{type(exc).__name__}: {exc}",
        })
    finally:
        _training_lock.release()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _segments() -> pd.DataFrame:
    return pd.read_csv(DATA_PROCESSED / "customer_segments.csv")


# ---------------------------------------------------------------------------
# Infra
# ---------------------------------------------------------------------------

@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/health", summary="Health check", tags=["Infra"])
def health() -> dict[str, str]:
    """Verifica se a API está no ar.

    Retorna `{"status": "ok"}` quando o serviço está saudável.
    Usado por load balancers, Docker healthcheck e monitoramento externo.
    """
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Treinamento
# ---------------------------------------------------------------------------

@app.post("/train", summary="Iniciar treinamento", tags=["Treinamento"], status_code=202)
def trigger_training(background_tasks: BackgroundTasks) -> TrainResponse:
    """Dispara o pipeline completo de treinamento em background.

    Executa as etapas na ordem: EDA → preparação de dados → feature engineering
    → clustering → clustering melhorado → recomendação → monitoramento.

    Apenas um treinamento pode rodar por vez. Se já houver um em andamento,
    retorna 409. Use `GET /train/status/{job_id}` para acompanhar o progresso.

    Retorna imediatamente com `job_id` e status `running`.
    Tempo médio observado: **~4 minutos e 30 segundos** (266s no hardware de referência).
    """
    if not _training_lock.acquire(blocking=False):
        raise HTTPException(status_code=409, detail="Já existe um treinamento em andamento.")

    job_id = str(uuid.uuid4())
    started_at = datetime.now().isoformat()
    _training_jobs[job_id] = {
        "job_id": job_id,
        "status": "running",
        "message": "Pipeline iniciado. Acompanhe o progresso em /train/status/" + job_id,
        "started_at": started_at,
        "finished_at": None,
        "duration_seconds": None,
        "metrics": None,
        "error": None,
    }
    background_tasks.add_task(_run_pipeline, job_id)
    return TrainResponse(
        job_id=job_id,
        status="running",
        message="Pipeline iniciado. Acompanhe o progresso em /train/status/" + job_id,
        started_at=started_at,
    )


@app.get("/train/status/{job_id}", summary="Status do treinamento", tags=["Treinamento"])
def get_training_status(
    job_id: Annotated[str, Path(description="ID retornado pelo POST /train")],
) -> TrainStatusResponse:
    """Retorna o status atual de um job de treinamento.

    - `running`: pipeline ainda em execução.
    - `completed`: pipeline concluído com sucesso. O campo `metrics` contém
      os principais resultados (silhouette, hit rate, etc.).
    - `failed`: pipeline falhou. O campo `error` descreve a causa.

    Os modelos são atualizados automaticamente ao final de um job `completed` —
    as próximas chamadas a `/recommend` e `/segment` já usarão os novos modelos.
    """
    job = _training_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"job_id '{job_id}' não encontrado.")
    return TrainStatusResponse(**job)


@app.get("/train", summary="Listar jobs de treinamento", tags=["Treinamento"])
def list_training_jobs() -> list[TrainStatusResponse]:
    """Lista todos os jobs de treinamento da sessão atual (mais recentes primeiro)."""
    return [TrainStatusResponse(**job) for job in reversed(list(_training_jobs.values()))]


# ---------------------------------------------------------------------------
# Segmentação
# ---------------------------------------------------------------------------

@app.get("/segments", summary="Lista de segmentos", tags=["Segmentação"])
def get_segments() -> list[dict[str, object]]:
    """Lista todos os segmentos de clientes disponíveis.

    Retorna os segmentos gerados pelo clustering com nome, id e quantidade de clientes,
    útil para descobrir quais `cluster_id` podem ser usados em `/recommend/segment/{cluster_id}`.
    """
    return list_segments()


@app.get("/segment/{customer_unique_id}", summary="Segmento do cliente", tags=["Segmentação"])
def get_segment(customer_unique_id: str) -> dict[str, object]:
    """Retorna o segmento de comportamento de compra de um cliente.

    Consulta o resultado pré-computado pelo pipeline de clustering (K-Means sobre
    features RFM + perfil de categoria). O segmento é atribuído offline — a API
    apenas recupera o valor armazenado, sem inferência em tempo real.

    - **customer_unique_id**: identificador único do cliente no dataset Olist.
      Corresponde ao campo `customer_unique_id` (não `customer_id`), pois um
      mesmo cliente pode ter múltiplos `customer_id` em pedidos distintos.

    Retorna:
    - `cluster_id`: índice numérico do cluster (0-based).
    - `segment_label`: nome de negócio do segmento
      (ex: "Clientes VIP recentes", "Compradores ocasionais").

    Erros:
    - `404`: cliente não encontrado no dataset processado.
      Ocorre para clientes novos (cold start) ou IDs inválidos.
    """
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


# ---------------------------------------------------------------------------
# Recomendação
# ---------------------------------------------------------------------------

@app.get("/recommend/segment/{cluster_id}", summary="Recomendações para um segmento", tags=["Recomendação"])
def get_segment_recommendations(
    cluster_id: Annotated[int, Path(description="ID do segmento (veja /segments)")],
    top_n: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict[str, object]:
    """Retorna os produtos mais populares dentro de um segmento de clientes.

    Ao contrário de `/recommend/{customer_unique_id}`, este endpoint não filtra por
    histórico individual — retorna os produtos com maior volume de compra agregado
    entre todos os clientes do segmento. Adequado para campanhas de marketing em lote,
    emails segmentados e banners personalizados por grupo.

    - **cluster_id**: índice do segmento (obtenha a lista em `/segments`).
    - **top_n**: quantidade de produtos a retornar (1–50, padrão 10).

    Erros:
    - `404`: `cluster_id` inexistente.
    """
    recommendations = recommend_for_segment(cluster_id, top_n=top_n)
    if not recommendations:
        raise HTTPException(status_code=404, detail=f"cluster_id {cluster_id} não encontrado")
    return {
        "cluster_id": cluster_id,
        "top_n": top_n,
        "recommendations": recommendations,
    }


@app.get("/recommend/{customer_unique_id}", summary="Recomendações de produtos", tags=["Recomendação"])
def get_recommendations(
    customer_unique_id: str,
    top_n: Annotated[int, Query(ge=1, le=50)] = 10,
) -> dict[str, object]:
    """Retorna produtos recomendados para um cliente com base em similaridade de perfil.

    A recomendação segue a abordagem de filtragem colaborativa por segmento:
    1. Identifica o cluster do cliente-alvo.
    2. Dentro do cluster, encontra os K vizinhos mais próximos por distância de cosseno
       sobre as features RFM normalizadas.
    3. Agrega os produtos comprados por esses vizinhos.
    4. Remove produtos que o próprio cliente já comprou.
    5. Retorna os `top_n` produtos com maior score agregado.

    Essa abordagem é adequada ao dataset Olist, onde 96% dos clientes têm apenas
    1 pedido — tornando collaborative filtering individual inviável.

    - **customer_unique_id**: identificador único do cliente.
    - **top_n**: quantidade de produtos a retornar (1–50, padrão 10).

    Cold start: clientes não encontrados no dataset recebem os produtos mais
    populares do segmento mais próximo como fallback.
    """
    recommendations = recommend_for_customer(customer_unique_id, top_n=top_n)
    return {
        "customer_unique_id": customer_unique_id,
        "recommendations": recommendations,
    }
