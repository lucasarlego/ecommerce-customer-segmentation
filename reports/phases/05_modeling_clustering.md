# 05 - Modeling: Clustering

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
 k  silhouette_score  davies_bouldin_index      inertia
 3          0.153705              2.333913 2.528258e+06
 4          0.054296              2.185102 2.442521e+06
 5          0.125780              2.029303 2.348379e+06
 6          0.127827              1.856269 2.257634e+06
 7          0.125967              1.905751 2.173663e+06
 8          0.164850              1.555237 2.077669e+06
```

## Modelo escolhido
- Melhor `k`: 8.
- Melhor silhouette: 0.164850.
- Runs MLflow registradas com sucesso: 6.

## Perfil dos segmentos
```text
 cluster_id  customers  recency_mean  frequency_mean  monetary_mean  avg_review_score  customer_share                        segment_label
          0       3609    278.376559        1.013300     146.853386          4.249863        0.038658               Compradores ocasionais
          1      17878    241.471361        1.038147     147.513960          4.150990        0.191499               Compradores ocasionais
          2      56517    237.062105        1.035600     170.029246          4.145163        0.605379               Compradores ocasionais
          3          1    714.000000        1.000000     143.460000          1.000000        0.000011      Clientes de alto valor inativos
          4       2934    259.031697        1.013292     146.001779          4.263662        0.031427               Compradores ocasionais
          5       5305    202.633365        1.022620     244.643536          4.127631        0.056824                Clientes VIP recentes
          6       1716    261.702797        1.078671     107.592698          4.239037        0.018381               Compradores ocasionais
          7       5398    224.023342        1.015561     135.607017          4.215382        0.057820 Compradores recentes de baixo ticket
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
- `reports/data/clustering_experiments.csv`
- `reports/data/segment_summary.csv`
