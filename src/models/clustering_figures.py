from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA

from src.config import DATA_PROCESSED, FIGURES_DIR, MODELS_DIR, REPORTS_DATA_DIR, ensure_project_dirs


def _save_line(df: pd.DataFrame, y: str, title: str, ylabel: str, filename: str) -> None:
    plt.figure(figsize=(8, 5))
    plt.plot(df["k"], df[y], marker="o", linewidth=2)
    plt.title(title)
    plt.xlabel("Numero de clusters (k)")
    plt.ylabel(ylabel)
    plt.xticks(df["k"])
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / filename, dpi=150)
    plt.close()


def generate_clustering_figures() -> None:
    ensure_project_dirs()
    experiments = pd.read_csv(REPORTS_DATA_DIR / "clustering_experiments.csv")
    segments = pd.read_csv(REPORTS_DATA_DIR / "segment_summary.csv")
    features = pd.read_csv(DATA_PROCESSED / "customer_features.csv")
    customer_segments = pd.read_csv(DATA_PROCESSED / "customer_segments.csv")
    x_scaled = np.load(MODELS_DIR / "customer_feature_matrix_scaled.npy")

    _save_line(
        experiments,
        "silhouette_score",
        "Silhouette Score por k",
        "Silhouette Score",
        "clustering_silhouette_by_k.png",
    )
    _save_line(
        experiments,
        "davies_bouldin_index",
        "Davies-Bouldin Index por k",
        "Davies-Bouldin Index",
        "clustering_davies_bouldin_by_k.png",
    )
    _save_line(
        experiments,
        "inertia",
        "Inercia por k",
        "Inercia",
        "clustering_inertia_by_k.png",
    )

    ordered_segments = segments.sort_values("customers", ascending=False)
    plt.figure(figsize=(10, 5))
    plt.bar(ordered_segments["cluster_id"].astype(str), ordered_segments["customers"])
    plt.title("Tamanho dos clusters")
    plt.xlabel("Cluster")
    plt.ylabel("Clientes")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clustering_cluster_sizes.png", dpi=150)
    plt.close()

    profile = segments.set_index("cluster_id")[["recency_mean", "frequency_mean", "monetary_mean"]]
    normalized_profile = (profile - profile.min()) / (profile.max() - profile.min())
    normalized_profile = normalized_profile.fillna(0)
    plt.figure(figsize=(10, 5))
    for column in normalized_profile.columns:
        plt.plot(normalized_profile.index.astype(str), normalized_profile[column], marker="o", label=column)
    plt.title("Perfil relativo dos clusters")
    plt.xlabel("Cluster")
    plt.ylabel("Valor normalizado entre clusters")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clustering_segment_profile.png", dpi=150)
    plt.close()

    sample = (
        features.merge(customer_segments[["customer_unique_id", "cluster_id"]], on="customer_unique_id", how="inner")
        .sample(n=min(12000, len(features)), random_state=42)
    )
    plt.figure(figsize=(9, 6))
    scatter = plt.scatter(
        sample["recency"],
        sample["monetary"],
        c=sample["cluster_id"],
        cmap="tab10",
        alpha=0.35,
        s=10,
    )
    plt.colorbar(scatter, label="Cluster")
    plt.title("Recency vs Monetary por cluster")
    plt.xlabel("Recency em dias")
    plt.ylabel("Monetary")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clustering_recency_monetary_scatter.png", dpi=150)
    plt.close()

    pca_sample_size = min(20000, len(features))
    pca_sample = features[["customer_unique_id"]].sample(n=pca_sample_size, random_state=42)
    pca_positions = pca_sample.index.to_numpy()
    pca = PCA(n_components=2, random_state=42)
    projection = pca.fit_transform(x_scaled[pca_positions])
    pca_plot = pca_sample.merge(customer_segments, on="customer_unique_id", how="left")
    plt.figure(figsize=(10, 7))
    scatter = plt.scatter(
        projection[:, 0],
        projection[:, 1],
        c=pca_plot["cluster_id"],
        cmap="tab10",
        alpha=0.45,
        s=10,
    )
    plt.colorbar(scatter, label="Cluster")
    plt.title("Clusters projetados em plano cartesiano com PCA")
    plt.xlabel(f"Componente principal 1 ({pca.explained_variance_ratio_[0] * 100:.1f}% da variancia)")
    plt.ylabel(f"Componente principal 2 ({pca.explained_variance_ratio_[1] * 100:.1f}% da variancia)")
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "clustering_pca_2d_clusters.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    generate_clustering_figures()
