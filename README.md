# Ecommerce Customer Segmentation

Projeto academico de Ciencia de Dados Aplicada usando CRISP-DM completo sobre o dataset publico Brazilian E-Commerce Public Dataset by Olist.

O objetivo e segmentar clientes com RFM + clustering nao supervisionado e recomendar produtos por similaridade entre clientes do mesmo segmento.

## Estrutura do Repositorio

- `data/raw/`: CSVs originais do Olist.
- `data/processed/`: bases processadas e features.
- `src/`: codigo fonte do pipeline, modelos e API.
- `models/`: artefatos serializados.
- `reports/`: documentacao, metricas, tabelas e figuras.
- `tests/`: validacoes automatizadas.

## Como rodar o projeto

No Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m src.main
.venv\Scripts\python -m pytest -q
```

Para subir a API:

```powershell
.venv\Scripts\python -m uvicorn src.api.app:app --reload
```

Endpoints:

- `GET /health`
- `GET /segment/{customer_unique_id}`
- `GET /recommend/{customer_unique_id}?top_n=10`

## Resultados principais

- Clientes unicos: 96.096.
- Clientes com apenas 1 pedido: 96,88%.
- Clientes com features para modelagem: 93.358.
- Melhor K-Means: `k=8`, silhouette 0,164850 e Davies-Bouldin 1,555237.
- Recomendacao offline: Precision@10 0,0068 e Hit Rate@10 0,065 em 1.000 clientes avaliados.

## Ponto de atencao para revisao tecnica

A segmentacao atual deve ser tratada como baseline funcional, nao como versao final estatisticamente forte. O melhor K-Means encontrado no pipeline principal foi `k=8`, com Silhouette `0,164850` e Davies-Bouldin `1,555237`. Esses valores indicam que existe alguma estrutura nos dados, mas a separacao dos clusters ainda e fraca/moderada.

O grafico PCA 2D em `reports/figures/clustering_pca_2d_clusters.png` mostra sobreposicao relevante entre grupos. Alem disso, o cluster `2` concentra cerca de 60,5% dos clientes, enquanto o cluster `3` tem apenas 1 cliente. Isso sugere que parte da segmentacao esta capturando outliers ou casos extremos em vez de segmentos de negocio bem separados.

Foi criada uma etapa diagnostica em `reports/08_outliers_dimensionality.md` para investigar o problema sem substituir a versao atual. Os principais achados foram:

- 25.065 clientes foram marcados como outliers por IQR em pelo menos uma feature principal, cerca de 26,85% da base.
- As features com mais outliers foram `avg_review_score`, `monetary`, `avg_freight_ratio` e `frequency`.
- Remover outliers por IQR diretamente piorou as metricas: Silhouette `0,151470` e Davies-Bouldin `2,287567`.
- A maior Silhouette apareceu em `log_remove_outliers_pca90`, com `0,186475`, mas o Davies-Bouldin ficou pior que a baseline.
- A melhor alternativa equilibrada foi `pca95_current_features`, com `k=7`, Silhouette `0,183437` e Davies-Bouldin `1,475465`.

Perguntas para discutir com seniors:

- Faz sentido manter K-Means para esse tipo de base, considerando que 96,88% dos clientes tem apenas um pedido?
- Devemos aplicar `log1p` em `monetary`, `frequency`, `recency` e `avg_freight_ratio` antes da normalizacao?
- Outliers devem ser removidos, winsorizados/capados ou apenas tratados por transformacao?
- PCA preservando 95% da variancia deveria entrar no pipeline final ou ficar apenas como diagnostico?
- Seria melhor separar a segmentacao em duas etapas: primeiro RFM puro, depois categorias apenas para descrever os segmentos?
- Devemos testar algoritmos alternativos, como Gaussian Mixture, DBSCAN/HDBSCAN ou clustering hierarquico, antes de defender o modelo final?
- Qual criterio minimo de negocio devemos exigir para aceitar um cluster, por exemplo tamanho minimo de 1% da base?

### Mapa de evidencias para apoiar a conversa

Use esta lista para mostrar rapidamente aos seniors onde cada ponto foi medido, em vez de explicar apenas verbalmente.

| Pergunta tecnica | Onde mostrar | O que procurar |
|---|---|---|
| Faz sentido manter K-Means se 96,88% dos clientes tem apenas um pedido? | `reports/02_eda_data_understanding.md`, `reports/eda_metrics.json`, `src/data/eda.py` | Procurar o indicador `one_order_customer_share` e a interpretacao da EDA sobre baixa recorrencia. |
| Onde vejo a relacao de pedidos por cliente? | `src/data/eda.py` | Procurar o calculo `customer_order_counts = orders_customers.groupby("customer_unique_id")["order_id"].nunique()` e a variavel `one_order_share`. |
| Como foram construidas as features usadas no clustering? | `reports/04_feature_engineering.md`, `reports/feature_summary.csv`, `src/features/build_features.py` | Ver RFM, top 20 categorias, review medio, pagamento preferido e `avg_freight_ratio`. |
| Devemos aplicar `log1p` antes da normalizacao? | `reports/08_outliers_dimensionality.md`, `reports/dimensionality_experiment_summary.csv`, `src/models/outlier_dimensionality_analysis.py` | Comparar `baseline_current_features` com `log_core_features` e `log_remove_outliers_pca90`. |
| Outliers devem ser removidos, capados ou transformados? | `reports/outlier_summary.csv`, `reports/outlier_by_current_cluster.csv`, `reports/figures/outliers_feature_boxplots.png`, `reports/08_outliers_dimensionality.md` | Ver quais features tem mais outliers, quantos clientes seriam afetados e como a remocao direta piorou as metricas. |
| Onde vejo como o PCA foi feito? | `src/models/outlier_dimensionality_analysis.py`, `src/models/clustering_figures.py` | Procurar `PCA(n_components=0.90)`, `PCA(n_components=0.95)` e o grafico 2D `clustering_pca_2d_clusters.png`. |
| PCA 95% deveria entrar no pipeline final? | `reports/dimensionality_experiment_summary.csv`, `reports/figures/dimensionality_pca_cumulative_variance.png`, `reports/08_outliers_dimensionality.md` | Comparar `pca95_current_features` com a baseline: Silhouette `0,183437` vs `0,164850` e Davies-Bouldin `1,475465` vs `1,555237`. |
| Como foi escolhido `k=8` na versao atual? | `reports/05_modeling_clustering.md`, `reports/clustering_experiments.csv`, `src/models/clustering.py` | Ver a busca de `k=3` a `k=8`, Silhouette, Davies-Bouldin e inercia. |
| Onde vejo a separacao visual dos clusters? | `reports/05_modeling_clustering.md`, `reports/figures/clustering_pca_2d_clusters.png`, `reports/figures/clustering_recency_monetary_scatter.png` | Observar sobreposicao dos pontos e diferenca entre visualizacao PCA e plano `recency` vs `monetary`. |
| Onde vejo o tamanho de cada cluster? | `reports/segment_summary.csv`, `reports/figures/clustering_cluster_sizes.png`, `reports/05_modeling_clustering.md` | Ver que o cluster `2` concentra cerca de 60,5% da base e que o cluster `3` tem apenas 1 cliente. |
| Quais artefatos nao foram alterados pela investigacao? | `reports/08_outliers_dimensionality.md`, `models/`, `data/processed/customer_segments.csv` | Confirmar que a investigacao foi paralela e nao substituiu `kmeans.joblib`, `scaler.joblib` nem os segmentos atuais. |
| Como reproduzir a investigacao completa? | `.venv`, `src/models/outlier_dimensionality_analysis.py` | Executar `.venv\Scripts\python -m src.models.outlier_dimensionality_analysis` e conferir os arquivos gerados em `reports/`. |

## Relatorios

Os relatorios separados por etapa estao em `reports/`, incluindo EDA, preparacao, feature engineering, clustering, recomendacao, API e monitoramento.

---
*Projeto desenvolvido para AV2 de Ciencia de Dados Aplicada.*
