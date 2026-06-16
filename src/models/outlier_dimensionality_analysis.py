from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import DATA_PROCESSED, FIGURES_DIR, RANDOM_STATE, REPORTS_DATA_DIR, REPORTS_PHASES_DIR, ensure_project_dirs
from src.models.clustering import get_feature_columns


CORE_OUTLIER_COLUMNS = ["recency", "frequency", "monetary", "avg_freight_ratio", "avg_review_score"]


@dataclass
class ExperimentResult:
    variant: str
    rows: int
    features: int
    best_k: int
    silhouette_score: float
    davies_bouldin_index: float
    inertia: float
    pca_components: int | None = None
    explained_variance: float | None = None


def _iqr_bounds(series: pd.Series) -> tuple[float, float]:
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def detect_outliers(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    diagnostics = features[["customer_unique_id", *CORE_OUTLIER_COLUMNS]].copy()
    summary_rows = []
    for column in CORE_OUTLIER_COLUMNS:
        lower, upper = _iqr_bounds(diagnostics[column])
        flag = diagnostics[column].lt(lower) | diagnostics[column].gt(upper)
        diagnostics[f"outlier_iqr_{column}"] = flag
        summary_rows.append(
            {
                "feature": column,
                "lower_bound": lower,
                "upper_bound": upper,
                "outliers": int(flag.sum()),
                "outlier_pct": round(float(flag.mean() * 100), 4),
                "min": float(diagnostics[column].min()),
                "median": float(diagnostics[column].median()),
                "max": float(diagnostics[column].max()),
            }
        )

    flag_columns = [col for col in diagnostics.columns if col.startswith("outlier_iqr_")]
    diagnostics["outlier_feature_count"] = diagnostics[flag_columns].sum(axis=1)
    diagnostics["is_any_iqr_outlier"] = diagnostics["outlier_feature_count"].gt(0)
    summary = pd.DataFrame(summary_rows)
    return diagnostics, summary


def _plot_outlier_figures(features: pd.DataFrame, diagnostics: pd.DataFrame, segments: pd.DataFrame, summary: pd.DataFrame) -> None:
    plot_data = features[CORE_OUTLIER_COLUMNS].copy()
    fig, axes = plt.subplots(1, len(CORE_OUTLIER_COLUMNS), figsize=(16, 5))
    for axis, column in zip(axes, CORE_OUTLIER_COLUMNS):
        axis.boxplot(plot_data[column].dropna(), vert=True, showfliers=True)
        axis.set_title(column)
        axis.set_xticks([])
    fig.suptitle("Boxplots das features com outliers")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "outliers_feature_boxplots.png", dpi=150)
    plt.close()

    plt.figure(figsize=(9, 5))
    plt.bar(summary["feature"], summary["outlier_pct"])
    plt.title("Percentual de outliers por feature usando regra IQR")
    plt.xlabel("Feature")
    plt.ylabel("Outliers (%)")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "outliers_iqr_pct_by_feature.png", dpi=150)
    plt.close()

    outlier_by_cluster = (
        diagnostics[["customer_unique_id", "is_any_iqr_outlier"]]
        .merge(segments[["customer_unique_id", "cluster_id"]], on="customer_unique_id", how="inner")
        .groupby("cluster_id")
        .agg(customers=("customer_unique_id", "count"), outliers=("is_any_iqr_outlier", "sum"))
        .reset_index()
    )
    outlier_by_cluster["outlier_pct"] = outlier_by_cluster["outliers"] / outlier_by_cluster["customers"] * 100
    plt.figure(figsize=(9, 5))
    plt.bar(outlier_by_cluster["cluster_id"].astype(str), outlier_by_cluster["outlier_pct"])
    plt.title("Percentual de clientes outliers por cluster atual")
    plt.xlabel("Cluster atual")
    plt.ylabel("Outliers (%)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "outliers_pct_by_current_cluster.png", dpi=150)
    plt.close()


def _prepare_matrix(features: pd.DataFrame, feature_columns: list[str], variant: str) -> tuple[pd.DataFrame, np.ndarray, int | None, float | None]:
    working = features.copy()
    columns = feature_columns.copy()

    if "log" in variant:
        for column in ["recency", "frequency", "monetary", "avg_freight_ratio"]:
            working[column] = np.log1p(working[column].clip(lower=0))

    if "remove_outliers" in variant:
        diagnostics, _ = detect_outliers(working)
        keep_ids = diagnostics.loc[~diagnostics["is_any_iqr_outlier"], "customer_unique_id"]
        working = working[working["customer_unique_id"].isin(keep_ids)].copy()

    x = working[columns].astype(float)
    x_scaled = StandardScaler().fit_transform(x)

    pca_components: int | None = None
    explained_variance: float | None = None
    if "pca90" in variant:
        pca = PCA(n_components=0.90, random_state=RANDOM_STATE)
        x_scaled = pca.fit_transform(x_scaled)
        pca_components = int(pca.n_components_)
        explained_variance = float(pca.explained_variance_ratio_.sum())
    elif "pca95" in variant:
        pca = PCA(n_components=0.95, random_state=RANDOM_STATE)
        x_scaled = pca.fit_transform(x_scaled)
        pca_components = int(pca.n_components_)
        explained_variance = float(pca.explained_variance_ratio_.sum())

    return working, x_scaled, pca_components, explained_variance


def _run_kmeans_search(variant: str, features: pd.DataFrame, feature_columns: list[str]) -> tuple[ExperimentResult, pd.DataFrame]:
    working, x_scaled, pca_components, explained_variance = _prepare_matrix(features, feature_columns, variant)
    rows = []
    sample_size = min(10000, len(working))
    for k in range(3, 9):
        model = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        labels = model.fit_predict(x_scaled)
        rows.append(
            {
                "variant": variant,
                "k": k,
                "rows": len(working),
                "features": x_scaled.shape[1],
                "silhouette_score": float(
                    silhouette_score(x_scaled, labels, sample_size=sample_size, random_state=RANDOM_STATE)
                ),
                "davies_bouldin_index": float(davies_bouldin_score(x_scaled, labels)),
                "inertia": float(model.inertia_),
                "min_cluster_size": int(pd.Series(labels).value_counts().min()),
                "max_cluster_size": int(pd.Series(labels).value_counts().max()),
            }
        )

    details = pd.DataFrame(rows)
    best = details.sort_values(["silhouette_score", "davies_bouldin_index"], ascending=[False, True]).iloc[0]
    result = ExperimentResult(
        variant=variant,
        rows=int(best["rows"]),
        features=int(best["features"]),
        best_k=int(best["k"]),
        silhouette_score=float(best["silhouette_score"]),
        davies_bouldin_index=float(best["davies_bouldin_index"]),
        inertia=float(best["inertia"]),
        pca_components=pca_components,
        explained_variance=explained_variance,
    )
    return result, details


def _plot_pca_diagnostics(features: pd.DataFrame, feature_columns: list[str]) -> None:
    x_scaled = StandardScaler().fit_transform(features[feature_columns].astype(float))
    pca = PCA(random_state=RANDOM_STATE)
    pca.fit(x_scaled)
    cumulative = np.cumsum(pca.explained_variance_ratio_)
    components = np.arange(1, len(cumulative) + 1)

    plt.figure(figsize=(9, 5))
    plt.plot(components, cumulative, marker="o", linewidth=2)
    plt.axhline(0.80, color="gray", linestyle="--", linewidth=1)
    plt.axhline(0.90, color="black", linestyle="--", linewidth=1)
    plt.title("Variancia explicada acumulada por PCA")
    plt.xlabel("Numero de componentes")
    plt.ylabel("Variancia explicada acumulada")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dimensionality_pca_cumulative_variance.png", dpi=150)
    plt.close()


def _plot_experiment_comparison(summary: pd.DataFrame) -> None:
    ordered = summary.sort_values("silhouette_score", ascending=False)
    plt.figure(figsize=(11, 5))
    plt.bar(ordered["variant"], ordered["silhouette_score"])
    plt.title("Comparacao de variantes por Silhouette")
    plt.xlabel("Variante")
    plt.ylabel("Melhor Silhouette")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dimensionality_variant_silhouette_comparison.png", dpi=150)
    plt.close()

    plt.figure(figsize=(11, 5))
    plt.bar(ordered["variant"], ordered["davies_bouldin_index"])
    plt.title("Comparacao de variantes por Davies-Bouldin")
    plt.xlabel("Variante")
    plt.ylabel("Davies-Bouldin do melhor k")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "dimensionality_variant_davies_comparison.png", dpi=150)
    plt.close()


def write_report(
    outlier_summary: pd.DataFrame,
    outlier_cluster_summary: pd.DataFrame,
    experiment_summary: pd.DataFrame,
    experiment_details: pd.DataFrame,
) -> None:
    best_variant = experiment_summary.sort_values(
        ["silhouette_score", "davies_bouldin_index"], ascending=[False, True]
    ).iloc[0]
    baseline = experiment_summary[experiment_summary["variant"].eq("baseline_current_features")].iloc[0]
    balanced_candidates = experiment_summary[
        experiment_summary["silhouette_score"].gt(baseline["silhouette_score"])
        & experiment_summary["davies_bouldin_index"].lt(baseline["davies_bouldin_index"])
    ]
    if balanced_candidates.empty:
        balanced_variant = best_variant
    else:
        balanced_variant = balanced_candidates.sort_values(
            ["silhouette_score", "davies_bouldin_index"], ascending=[False, True]
        ).iloc[0]

    report = f"""# 08 - Analise de Outliers e Dimensionalidade

## Objetivo
Investigar se outliers e ajustes de dimensionalidade poderiam melhorar a separacao dos clusters, mantendo a segmentacao atual como baseline e sem substituir os artefatos finais ja gerados.

## Codigo executado
`python -m src.models.outlier_dimensionality_analysis`

## Regra operacional
Esta etapa segue a mesma logica do restante do projeto: codificar, executar, analisar os resultados e documentar. Os experimentos abaixo sao diagnosticos; eles nao alteram `models/kmeans.joblib`, `models/scaler.joblib` nem `data/processed/customer_segments.csv`.

## Diagnostico de outliers
```text
{outlier_summary.to_string(index=False)}
```

## Outliers por cluster atual
```text
{outlier_cluster_summary.to_string(index=False)}
```

## Experimentos de ajuste
Foram comparadas variantes com as features atuais, transformacao logaritmica, remocao de outliers por IQR e reducao dimensional com PCA preservando 90% ou 95% da variancia.

Resumo dos melhores resultados por variante:
```text
{experiment_summary.to_string(index=False)}
```

Detalhe por `k`:
```text
{experiment_details.to_string(index=False)}
```

## Graficos

### 1. Onde estao os outliers nas features principais?
![Boxplots de outliers](figures/outliers_feature_boxplots.png)

Os boxplots mostram que `monetary` e `avg_freight_ratio` possuem caudas longas. Isso explica parte da dificuldade do K-Means, porque centroides sao sensiveis a valores extremos mesmo apos normalizacao.

### 2. Qual feature concentra mais outliers?
![Percentual de outliers por feature](figures/outliers_iqr_pct_by_feature.png)

Este grafico quantifica a proporcao de outliers detectada por IQR em cada feature principal. Ele ajuda a decidir se uma transformacao como `log1p` e mais adequada do que simplesmente remover clientes.

### 3. Os outliers estao concentrados em algum cluster atual?
![Outliers por cluster](figures/outliers_pct_by_current_cluster.png)

Este grafico mostra a proporcao de outliers em cada cluster da versao mantida. Clusters com poucos clientes podem ter percentual alto, reforcando que alguns grupos estao capturando casos extremos em vez de segmentos amplos de negocio.

### 4. Quantas componentes PCA sao necessarias?
![Variancia acumulada PCA](figures/dimensionality_pca_cumulative_variance.png)

Este grafico mostra a variancia explicada acumulada pelas componentes principais. Como as primeiras duas componentes explicam pouco da variancia total, a visualizacao 2D serve para interpretacao, mas nao deve ser usada sozinha para decidir a qualidade dos clusters.

### 5. Qual variante melhora Silhouette?
![Comparacao Silhouette](figures/dimensionality_variant_silhouette_comparison.png)

Este grafico compara o melhor Silhouette encontrado em cada variante. A versao atual permanece como baseline para comparacao.

### 6. Qual variante melhora Davies-Bouldin?
![Comparacao Davies-Bouldin](figures/dimensionality_variant_davies_comparison.png)

Este grafico compara o Davies-Bouldin do melhor `k` de cada variante. Valores menores indicam clusters mais compactos e separados.

## Interpretacao
A segmentacao atual deve ser mantida como baseline, conforme solicitado. Ela foi a versao que alimentou os relatorios, recomendador e API ja existentes.

No diagnostico, o principal problema nao e apenas a escolha de `k`, mas a combinacao de dados com baixa recorrencia, caudas longas em valor monetario/frete e clusters pequenos capturando casos extremos. Isso e coerente com a EDA, que mostrou 96.88% de clientes com apenas um pedido.

Comparando variantes, a maior Silhouette apareceu em `{best_variant["variant"]}`, com `k={int(best_variant["best_k"])}`, silhouette `{best_variant["silhouette_score"]:.6f}` e Davies-Bouldin `{best_variant["davies_bouldin_index"]:.6f}`. Porem, essa variante nao e automaticamente a melhor decisao, porque o Davies-Bouldin ficou pior que a baseline.

A melhor alternativa equilibrada foi `{balanced_variant["variant"]}`, com `k={int(balanced_variant["best_k"])}`, silhouette `{balanced_variant["silhouette_score"]:.6f}` e Davies-Bouldin `{balanced_variant["davies_bouldin_index"]:.6f}`. Ela melhora a separacao pelo Silhouette e tambem reduz o Davies-Bouldin em relacao a baseline atual, que ficou com silhouette `{baseline["silhouette_score"]:.6f}` e Davies-Bouldin `{baseline["davies_bouldin_index"]:.6f}`.

Se o projeto fosse evoluir para uma proxima versao, eu priorizaria PCA preservando alta variancia, especialmente a configuracao de 95%, e testaria transformacoes logaritmicas nas variaveis monetarias com uma politica mais cuidadosa para outliers. Remover outliers por IQR de forma direta nao foi uma boa decisao isolada, porque descartou muitos clientes e piorou as metricas. A PCA e util para visualizacao e compressao, mas deve preservar variancia suficiente; usar apenas duas componentes melhora a leitura visual, nao necessariamente a qualidade real do modelo.

## Arquivos gerados
- `reports/outlier_diagnostics.csv`
- `reports/outlier_summary.csv`
- `reports/outlier_by_current_cluster.csv`
- `reports/dimensionality_experiment_details.csv`
- `reports/dimensionality_experiment_summary.csv`
- `reports/figures/outliers_feature_boxplots.png`
- `reports/figures/outliers_iqr_pct_by_feature.png`
- `reports/figures/outliers_pct_by_current_cluster.png`
- `reports/figures/dimensionality_pca_cumulative_variance.png`
- `reports/figures/dimensionality_variant_silhouette_comparison.png`
- `reports/figures/dimensionality_variant_davies_comparison.png`
"""
    (REPORTS_PHASES_DIR / "08_outliers_dimensionality.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_project_dirs()
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    feature_columns = get_feature_columns(features)

    diagnostics, outlier_summary = detect_outliers(features)
    outlier_cluster_summary = (
        diagnostics[["customer_unique_id", "is_any_iqr_outlier", "outlier_feature_count"]]
        .merge(segments[["customer_unique_id", "cluster_id"]], on="customer_unique_id", how="inner")
        .groupby("cluster_id")
        .agg(
            customers=("customer_unique_id", "count"),
            outliers=("is_any_iqr_outlier", "sum"),
            avg_outlier_feature_count=("outlier_feature_count", "mean"),
        )
        .reset_index()
    )
    outlier_cluster_summary["outlier_pct"] = (
        outlier_cluster_summary["outliers"] / outlier_cluster_summary["customers"] * 100
    )

    diagnostics.to_csv(REPORTS_DATA_DIR / "outlier_diagnostics.csv", index=False)
    outlier_summary.to_csv(REPORTS_DATA_DIR / "outlier_summary.csv", index=False)
    outlier_cluster_summary.to_csv(REPORTS_DATA_DIR / "outlier_by_current_cluster.csv", index=False)
    _plot_outlier_figures(features, diagnostics, segments, outlier_summary)
    _plot_pca_diagnostics(features, feature_columns)

    variants = [
        "baseline_current_features",
        "log_core_features",
        "remove_outliers_iqr",
        "pca90_current_features",
        "pca95_current_features",
        "log_remove_outliers_pca90",
    ]
    result_rows = []
    detail_frames = []
    for variant in variants:
        result, details = _run_kmeans_search(variant, features, feature_columns)
        result_rows.append(result.__dict__)
        detail_frames.append(details)

    experiment_summary = pd.DataFrame(result_rows)
    experiment_details = pd.concat(detail_frames, ignore_index=True)
    experiment_summary.to_csv(REPORTS_DATA_DIR / "dimensionality_experiment_summary.csv", index=False)
    experiment_details.to_csv(REPORTS_DATA_DIR / "dimensionality_experiment_details.csv", index=False)
    _plot_experiment_comparison(experiment_summary)
    write_report(outlier_summary, outlier_cluster_summary, experiment_summary, experiment_details)

    print(
        json.dumps(
            {
                "outlier_customers": int(diagnostics["is_any_iqr_outlier"].sum()),
                "outlier_pct": round(float(diagnostics["is_any_iqr_outlier"].mean() * 100), 4),
                "best_variant": experiment_summary.sort_values(
                    ["silhouette_score", "davies_bouldin_index"], ascending=[False, True]
                ).iloc[0].to_dict(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
