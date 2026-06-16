from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, MLFLOW_TRACKING_URI, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, ensure_project_dirs


ID_COLUMNS = {"customer_unique_id", "customer_state", "preferred_payment_type"}


SEGMENT_NAMES = {
    "vip_recent": "Clientes VIP recentes",
    "high_value_inactive": "Clientes de alto valor inativos",
    "recent_low_value": "Compradores recentes de baixo ticket",
    "occasional": "Compradores ocasionais",
    "category_focused": "Compradores com preferencia de categoria",
    "frequent": "Clientes frequentes",
}


def get_feature_columns(features: pd.DataFrame) -> list[str]:
    numeric_cols = features.select_dtypes(include="number").columns.tolist()
    return [col for col in numeric_cols if col not in ID_COLUMNS]


def _try_mlflow_log(k: int, metrics: dict[str, float], artifacts: list[Path]) -> bool:
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("olist_customer_clustering")
        with mlflow.start_run(run_name=f"kmeans_k_{k}"):
            mlflow.log_param("model", "KMeans")
            mlflow.log_param("k", k)
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
            for artifact in artifacts:
                if artifact.exists():
                    mlflow.log_artifact(str(artifact))
        return True
    except Exception as exc:
        fallback = REPORTS_DIR / "mlflow_fallback.log"
        with fallback.open("a", encoding="utf-8") as fp:
            fp.write(f"k={k}; mlflow_error={type(exc).__name__}: {exc}\n")
        return False


def _profile_segments(features: pd.DataFrame, labels: np.ndarray) -> pd.DataFrame:
    profiled = features.copy()
    profiled["cluster_id"] = labels
    summary = profiled.groupby("cluster_id").agg(
        customers=("customer_unique_id", "nunique"),
        recency_mean=("recency", "mean"),
        frequency_mean=("frequency", "mean"),
        monetary_mean=("monetary", "mean"),
        avg_review_score=("avg_review_score", "mean"),
    )
    summary["customer_share"] = summary["customers"] / len(profiled)
    return summary.reset_index()


def _assign_segment_labels(segment_summary: pd.DataFrame) -> dict[int, str]:
    summary = segment_summary.copy()
    labels: dict[int, str] = {}
    vip = summary.sort_values(["monetary_mean", "frequency_mean", "recency_mean"], ascending=[False, False, True]).iloc[0]
    labels[int(vip["cluster_id"])] = SEGMENT_NAMES["vip_recent"]

    remaining = summary[~summary["cluster_id"].isin(labels.keys())]
    if not remaining.empty:
        inactive = remaining.sort_values(["recency_mean", "monetary_mean"], ascending=[False, False]).iloc[0]
        labels[int(inactive["cluster_id"])] = SEGMENT_NAMES["high_value_inactive"]

    remaining = summary[~summary["cluster_id"].isin(labels.keys())]
    if not remaining.empty:
        recent = remaining.sort_values(["recency_mean", "monetary_mean"], ascending=[True, True]).iloc[0]
        labels[int(recent["cluster_id"])] = SEGMENT_NAMES["recent_low_value"]

    for cluster_id in summary["cluster_id"]:
        labels.setdefault(int(cluster_id), SEGMENT_NAMES["occasional"])
    return labels


def train_clustering() -> dict[str, object]:
    ensure_project_dirs()
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    feature_columns = get_feature_columns(features)
    x = features[feature_columns].astype(float)

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x)
    sample_size = min(10000, len(features))

    results = []
    best_model: KMeans | None = None
    best_score = -1.0
    mlflow_successes = 0
    for k in range(3, 9):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(x_scaled)
        silhouette = silhouette_score(x_scaled, labels, sample_size=sample_size, random_state=RANDOM_STATE)
        davies_bouldin = davies_bouldin_score(x_scaled, labels)
        metrics = {
            "silhouette_score": float(silhouette),
            "davies_bouldin_index": float(davies_bouldin),
            "inertia": float(model.inertia_),
        }
        row = {"k": k, **metrics}
        results.append(row)
        if _try_mlflow_log(k, metrics, []):
            mlflow_successes += 1
        if silhouette > best_score:
            best_score = float(silhouette)
            best_model = model

    if best_model is None:
        raise RuntimeError("No clustering model was trained.")

    best_labels = best_model.predict(x_scaled)
    segment_summary = _profile_segments(features, best_labels)
    label_map = _assign_segment_labels(segment_summary)
    segment_summary["segment_label"] = segment_summary["cluster_id"].map(label_map)

    segmented = features[["customer_unique_id", "customer_state", "preferred_payment_type"]].copy()
    segmented["cluster_id"] = best_labels
    segmented["segment_label"] = segmented["cluster_id"].map(label_map)

    results_df = pd.DataFrame(results).sort_values("k")
    best_k = int(best_model.n_clusters)
    results_df.to_csv(REPORTS_DIR / "clustering_experiments.csv", index=False)
    segment_summary.to_csv(REPORTS_DIR / "segment_summary.csv", index=False)
    segmented.to_csv(DATA_PROCESSED / "customer_segments.csv", index=False)
    np.save(MODELS_DIR / "customer_feature_matrix_scaled.npy", x_scaled)
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(best_model, MODELS_DIR / "kmeans.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
    joblib.dump(label_map, MODELS_DIR / "segment_labels.joblib")

    _register_best_model(best_model, scaler, best_k, best_score)

    metrics_out = {
        "best_k": best_k,
        "best_silhouette_score": best_score,
        "mlflow_successful_runs": mlflow_successes,
        "experiments": results,
        "feature_columns": feature_columns,
    }
    (REPORTS_DIR / "clustering_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    write_clustering_report(metrics_out, segment_summary, results_df)
    return metrics_out


def _register_best_model(model: KMeans, scaler: StandardScaler, k: int, silhouette: float) -> None:
    try:
        import mlflow
        import mlflow.sklearn

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("olist_customer_clustering")
        with mlflow.start_run(run_name=f"best_model_k_{k}"):
            mlflow.log_param("model", "KMeans")
            mlflow.log_param("k", k)
            mlflow.log_metric("silhouette_score", silhouette)
            mlflow.sklearn.log_model(
                model,
                artifact_path="kmeans",
                registered_model_name="olist-kmeans",
            )
    except Exception as exc:
        fallback = REPORTS_DIR / "mlflow_fallback.log"
        with fallback.open("a", encoding="utf-8") as fp:
            fp.write(f"register_error={type(exc).__name__}: {exc}\n")


def write_clustering_report(metrics: dict[str, object], segment_summary: pd.DataFrame, results_df: pd.DataFrame) -> None:
    report = f"""# 05 - Modeling: Clustering

## Objetivo
Segmentar clientes Olist com K-Means usando RFM, perfil de categoria, avaliacao, frete/preco e pagamento preferido.

## Codigo executado
`python -m src.models.clustering`

## Procedimento
- Features numericas normalizadas com `StandardScaler`.
- K-Means testado de `k=3` a `k=8`.
- Silhouette calculado em amostra de ate 10.000 clientes para viabilizar custo computacional.
- Davies-Bouldin calculado no conjunto completo.
- Scaler e modelo foram serializados em `models/`.

## Resultados dos experimentos
```text
{results_df.to_string(index=False)}
```

## Modelo escolhido
- Melhor `k`: {metrics["best_k"]}.
- Melhor silhouette: {metrics["best_silhouette_score"]:.6f}.
- Runs MLflow registradas com sucesso: {metrics["mlflow_successful_runs"]}.

## Perfil dos segmentos
```text
{segment_summary.to_string(index=False)}
```

## Interpretacao
Os segmentos foram nomeados por comportamento relativo de recencia, frequencia e valor. A interpretabilidade foi considerada junto com o silhouette; o resultado alimenta a recomendacao por similaridade dentro do mesmo cluster.

## Arquivos gerados
- `models/scaler.joblib`
- `models/kmeans.joblib`
- `models/feature_columns.joblib`
- `models/segment_labels.joblib`
- `models/customer_feature_matrix_scaled.npy`
- `data/processed/customer_segments.csv`
- `reports/clustering_experiments.csv`
- `reports/segment_summary.csv`
"""
    (REPORTS_DIR / "05_modeling_clustering.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    result = train_clustering()
    print(json.dumps(result, indent=2))
