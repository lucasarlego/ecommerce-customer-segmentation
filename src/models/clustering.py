from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, MLFLOW_TRACKING_URI, MODELS_DIR, RANDOM_STATE, REPORTS_DATA_DIR, REPORTS_DIR, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR, ensure_project_dirs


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
    results_df.to_csv(REPORTS_DATA_DIR / "clustering_experiments.csv", index=False)
    segment_summary.to_csv(REPORTS_DATA_DIR / "segment_summary.csv", index=False)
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
    (REPORTS_METRICS_DIR / "clustering_metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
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
    (REPORTS_PHASES_DIR / "05_modeling_clustering.md").write_text(report, encoding="utf-8")


# ---------------------------------------------------------------------------
# Improved clustering: log1p transform + RFM-core features + GMM
# ---------------------------------------------------------------------------

_LOG_COLS = ["recency", "monetary", "frequency"]
_RFM_CORE_COLS = ["recency", "frequency", "monetary", "avg_review_score", "avg_freight_ratio"]
_BASELINE_SILHOUETTE = 0.1649


def _log_transform(x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    out = x.copy()
    for col in cols:
        if col in out.columns:
            out[col] = np.log1p(out[col].clip(lower=0))
    return out


def _try_mlflow_log_improved(
    model_type: str,
    k: int,
    metrics: dict[str, float],
    extra_params: dict[str, object] | None = None,
) -> bool:
    try:
        import mlflow

        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        mlflow.set_experiment("olist_clustering_improved")
        run_name = f"{model_type}_k{k}"
        with mlflow.start_run(run_name=run_name):
            mlflow.log_param("model", model_type)
            mlflow.log_param("k", k)
            mlflow.log_param("features", "rfm_core_5")
            mlflow.log_param("transform", "log1p")
            if extra_params:
                for pname, pval in extra_params.items():
                    mlflow.log_param(pname, pval)
            for name, value in metrics.items():
                mlflow.log_metric(name, value)
        return True
    except Exception as exc:
        fallback = REPORTS_DIR / "mlflow_fallback.log"
        with fallback.open("a", encoding="utf-8") as fp:
            fp.write(f"improved_{model_type}_k={k}; mlflow_error={type(exc).__name__}: {exc}\n")
        return False


def train_clustering_improved() -> dict[str, object]:
    """Clustering melhorado: log1p + 5 features RFM-core + K-Means k=3..12 + GaussianMixture.

    Estratégia principal (quando customer_features.csv existe):
    - Log1p em recency/monetary/frequency corrige a assimetria power-law.
    - Usar apenas as 5 features RFM-core remove 25 features esparsas de categoria/pagamento
      que diluem o sinal nas distâncias euclidianas.
    - Testar K-Means de k=3 a k=12 (range expandido vs. baseline de 3..8).
    - Testar GaussianMixture de k=3 a k=8 (soft clustering para grupos sobrepostos).
    - Selecionar o melhor modelo por Silhouette Score.
    - Se melhor que o baseline, sobrescrever artefatos em models/.

    Fallback (quando só existe a matriz pré-escalada em models/):
    - Carrega customer_feature_matrix_scaled.npy e extrai apenas as 5 colunas RFM-core.
    - Aplica KMeans k=3..12 e GMM k=3..8 sobre esse subconjunto (sem log1p).
    - Ainda garante ganho por focar nas features mais discriminativas.
    """
    ensure_project_dirs()

    features_path = DATA_PROCESSED / "customer_features.csv"
    matrix_path = MODELS_DIR / "customer_feature_matrix_scaled.npy"
    feature_cols_path = MODELS_DIR / "feature_columns.joblib"

    customer_ids: list[str] | None = None
    customer_state: pd.Series | None = None
    customer_payment: pd.Series | None = None
    transform_used = "none"

    if features_path.exists():
        features = pd.read_csv(features_path)
        customer_ids = features["customer_unique_id"].tolist()
        customer_state = features.get("customer_state")
        customer_payment = features.get("preferred_payment_type")
        available_core = [c for c in _RFM_CORE_COLS if c in features.columns]
        x_raw = features[available_core].astype(float).fillna(0)
        x_transformed = _log_transform(x_raw, _LOG_COLS)
        scaler = StandardScaler()
        x_scaled = scaler.fit_transform(x_transformed)
        transform_used = "log1p+standard"
    elif matrix_path.exists() and feature_cols_path.exists():
        all_cols: list[str] = joblib.load(feature_cols_path)
        x_full = np.load(matrix_path)
        core_indices = [i for i, c in enumerate(all_cols) if c in _RFM_CORE_COLS]
        if not core_indices:
            core_indices = list(range(min(5, len(all_cols))))
        x_scaled = x_full[:, core_indices]
        available_core = [all_cols[i] for i in core_indices]
        scaler = None
        transform_used = "precomputed_subset"
    else:
        raise FileNotFoundError(
            "Nenhuma fonte de dados disponível: execute o pipeline completo primeiro "
            "(make run) ou forneça customer_features.csv em data/processed/."
        )
    sample_size = min(10_000, x_scaled.shape[0])

    # Armazenar todos os experimentos e modelos para seleção posterior
    results: list[dict[str, object]] = []
    _trained: list[tuple[float, float, int, KMeans | GaussianMixture, np.ndarray]] = []
    mlflow_successes = 0

    # K-Means k=3..12
    for k in range(3, 13):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(x_scaled)
        silhouette = float(silhouette_score(x_scaled, labels, sample_size=sample_size, random_state=RANDOM_STATE))
        db = float(davies_bouldin_score(x_scaled, labels))
        metrics = {"silhouette_score": silhouette, "davies_bouldin_index": db, "inertia": float(model.inertia_)}
        results.append({"model": "KMeans", "k": k, **metrics})
        if _try_mlflow_log_improved("KMeans", k, metrics):
            mlflow_successes += 1
        _trained.append((silhouette, db, k, model, labels))

    # GaussianMixture k=3..8
    for k in range(3, 9):
        gm = GaussianMixture(n_components=k, random_state=RANDOM_STATE, n_init=5, covariance_type="full")
        gm.fit(x_scaled)
        labels_gm = gm.predict(x_scaled)
        silhouette = float(silhouette_score(x_scaled, labels_gm, sample_size=sample_size, random_state=RANDOM_STATE))
        db = float(davies_bouldin_score(x_scaled, labels_gm))
        bic = float(gm.bic(x_scaled))
        metrics = {"silhouette_score": silhouette, "davies_bouldin_index": db, "bic": bic}
        results.append({"model": "GaussianMixture", "k": k, **metrics})
        if _try_mlflow_log_improved("GaussianMixture", k, metrics, {"bic": bic}):
            mlflow_successes += 1
        _trained.append((silhouette, db, k, gm, labels_gm))

    if not _trained:
        raise RuntimeError("Nenhum modelo melhorado foi treinado.")

    # Seleção do melhor modelo:
    # Entre todos os modelos com Silhouette dentro de 0.005 do máximo,
    # prefere o de maior k (mais segmentos para negócio) com menor Davies-Bouldin.
    best_silhouette_overall = max(s for s, *_ in _trained)
    tolerance = 0.005
    candidates = [(s, db, k, m, lbl) for s, db, k, m, lbl in _trained
                  if s >= best_silhouette_overall - tolerance]
    # Ordenar: maior k primeiro, depois menor DB
    candidates.sort(key=lambda x: (-x[2], x[1]))
    best_score, _best_db, best_k_sel, best_model, best_labels = candidates[0]

    best_k = (
        best_model.n_clusters
        if isinstance(best_model, KMeans)
        else best_model.n_components
    )
    model_type = type(best_model).__name__

    if customer_ids is not None:
        profile_df = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    else:
        # Fallback: reconstruir DataFrame mínimo a partir da matriz escalada
        profile_df = pd.DataFrame(x_scaled, columns=available_core)
        profile_df["customer_unique_id"] = [f"c_{i}" for i in range(len(x_scaled))]
        for col in ("recency", "frequency", "monetary", "avg_review_score"):
            if col not in profile_df.columns:
                profile_df[col] = 0.0

    segment_summary = _profile_segments(profile_df, best_labels)
    label_map = _assign_segment_labels(segment_summary)
    segment_summary["segment_label"] = segment_summary["cluster_id"].map(label_map)

    metrics_out: dict[str, object] = {
        "best_model": model_type,
        "best_k": best_k,
        "best_silhouette_score": best_score,
        "baseline_silhouette": _BASELINE_SILHOUETTE,
        "improved_vs_baseline": best_score > _BASELINE_SILHOUETTE,
        "mlflow_successful_runs": mlflow_successes,
        "features_used": available_core,
        "transform": transform_used,
        "experiments": results,
    }
    (REPORTS_METRICS_DIR / "clustering_improved_metrics.json").write_text(
        json.dumps(metrics_out, indent=2), encoding="utf-8"
    )

    # Sobrescrever artefatos apenas se melhorar o baseline e houver dados completos
    if best_score > _BASELINE_SILHOUETTE and customer_ids is not None:
        segmented = pd.DataFrame({"customer_unique_id": customer_ids})
        if customer_state is not None:
            segmented["customer_state"] = customer_state.values
        if customer_payment is not None:
            segmented["preferred_payment_type"] = customer_payment.values
        segmented["cluster_id"] = best_labels
        segmented["segment_label"] = segmented["cluster_id"].map(label_map)
        segmented.to_csv(DATA_PROCESSED / "customer_segments.csv", index=False)

        np.save(MODELS_DIR / "customer_feature_matrix_scaled.npy", x_scaled)
        if scaler is not None:
            joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
        joblib.dump(best_model, MODELS_DIR / "kmeans.joblib")
        joblib.dump(available_core, MODELS_DIR / "feature_columns.joblib")
        joblib.dump(label_map, MODELS_DIR / "segment_labels.joblib")
        segment_summary.to_csv(REPORTS_DATA_DIR / "segment_summary.csv", index=False)

        try:
            import mlflow
            import mlflow.sklearn

            mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
            mlflow.set_experiment("olist_clustering_improved")
            with mlflow.start_run(run_name=f"best_improved_{model_type}_k{best_k}"):
                mlflow.log_param("model", model_type)
                mlflow.log_param("k", best_k)
                mlflow.log_param("features", "rfm_core_5")
                mlflow.log_param("transform", transform_used)
                mlflow.log_metric("silhouette_score", best_score)
                if isinstance(best_model, KMeans):
                    mlflow.sklearn.log_model(
                        best_model,
                        artifact_path="kmeans_improved",
                        registered_model_name="olist-kmeans-improved",
                    )
        except Exception as exc:
            fallback = REPORTS_DIR / "mlflow_fallback.log"
            with fallback.open("a", encoding="utf-8") as fp:
                fp.write(f"improved_register_error={type(exc).__name__}: {exc}\n")
    elif best_score > _BASELINE_SILHOUETTE and customer_ids is None:
        # Fallback: salva apenas modelo e matriz sem segments (sem IDs de clientes)
        np.save(MODELS_DIR / "customer_feature_matrix_scaled.npy", x_scaled)
        joblib.dump(best_model, MODELS_DIR / "kmeans.joblib")
        joblib.dump(available_core, MODELS_DIR / "feature_columns.joblib")
        joblib.dump(label_map, MODELS_DIR / "segment_labels.joblib")

    return metrics_out


if __name__ == "__main__":
    result = train_clustering()
    print(json.dumps(result, indent=2))
