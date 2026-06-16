# 08 - Analise de Outliers e Dimensionalidade

## Objetivo
Investigar se outliers e ajustes de dimensionalidade poderiam melhorar a separacao dos clusters, mantendo a segmentacao atual como baseline e sem substituir os artefatos finais ja gerados.

## Codigo executado
`python -m src.models.outlier_dimensionality_analysis`

## Regra operacional
Esta etapa segue a mesma logica do restante do projeto: codificar, executar, analisar os resultados e documentar. Os experimentos abaixo sao diagnosticos; eles nao alteram `models/kmeans.joblib`, `models/scaler.joblib` nem `data/processed/customer_segments.csv`.

## Diagnostico de outliers
```text
          feature  lower_bound  upper_bound  outliers  outlier_pct  min     median          max
          recency  -234.000000   694.000000        26       0.0278 1.00 219.000000   714.000000
        frequency     1.000000     1.000000      2801       3.0003 1.00   1.000000    15.000000
         monetary  -116.240000   361.760000      7399       7.9254 9.59 107.780000 13664.080000
avg_freight_ratio    -0.237419     0.747698      6098       6.5318 0.00   0.224281    21.447059
 avg_review_score     2.500000     6.500000     11816      12.6567 1.00   5.000000     5.000000
```

## Outliers por cluster atual
```text
 cluster_id  customers  outliers  avg_outlier_feature_count  outlier_pct
          0       3609       727                   0.213356    20.144084
          1      17878      4984                   0.313514    27.877839
          2      56517     15526                   0.309482    27.471380
          3          1         1                   2.000000   100.000000
          4       2934       654                   0.245058    22.290389
          5       5305      1493                   0.311593    28.143261
          6       1716       390                   0.255828    22.727273
          7       5398      1290                   0.270656    23.897740
```

## Experimentos de ajuste
Foram comparadas variantes com as features atuais, transformacao logaritmica, remocao de outliers por IQR e reducao dimensional com PCA preservando 90% ou 95% da variancia.

Resumo dos melhores resultados por variante:
```text
                  variant  rows  features  best_k  silhouette_score  davies_bouldin_index      inertia  pca_components  explained_variance
baseline_current_features 93358        30       8          0.164850              1.555237 2.077669e+06             NaN                 NaN
        log_core_features 93358        30       7          0.174630              1.656658 2.165749e+06             NaN                 NaN
      remove_outliers_iqr 68293        30       3          0.151470              2.287567 1.712091e+06             NaN                 NaN
   pca90_current_features 93358        25       5          0.170593              1.492311 2.121398e+06            25.0            0.918063
   pca95_current_features 93358        27       7          0.183437              1.475465 2.093916e+06            27.0            0.974297
log_remove_outliers_pca90 71144        23       5          0.186475              1.755964 1.494930e+06            23.0            0.922912
```

Detalhe por `k`:
```text
                  variant  k  rows  features  silhouette_score  davies_bouldin_index      inertia  min_cluster_size  max_cluster_size
baseline_current_features  3 93358        30          0.153705              2.333913 2.528258e+06              1599             70265
baseline_current_features  4 93358        30          0.054296              2.185102 2.442521e+06              1213             65262
baseline_current_features  5 93358        30          0.125780              2.029303 2.348379e+06              2932             62006
baseline_current_features  6 93358        30          0.127827              1.856269 2.257634e+06              1215             60206
baseline_current_features  7 93358        30          0.125967              1.905751 2.173663e+06              1213             52739
baseline_current_features  8 93358        30          0.164850              1.555237 2.077669e+06                 1             56517
        log_core_features  3 93358        30          0.074696              2.578991 2.526974e+06              5311             67211
        log_core_features  4 93358        30          0.143849              2.123071 2.432237e+06              2427             67088
        log_core_features  5 93358        30          0.111599              1.924991 2.342373e+06              1221             64672
        log_core_features  6 93358        30          0.137879              1.929421 2.259193e+06              2631             58580
        log_core_features  7 93358        30          0.174630              1.656658 2.165749e+06                 1             59095
        log_core_features  8 93358        30          0.150034              1.495261 2.073003e+06                 1             60742
      remove_outliers_iqr  3 68293        30          0.151470              2.287567 1.712091e+06               953             51623
      remove_outliers_iqr  4 68293        30          0.149022              2.151952 1.645033e+06              2551             48367
      remove_outliers_iqr  5 68293        30          0.118825              2.090291 1.579759e+06              2551             44158
      remove_outliers_iqr  6 68293        30          0.115568              1.671722 1.510774e+06               782             46908
      remove_outliers_iqr  7 68293        30          0.122287              1.828873 1.449046e+06               782             39665
      remove_outliers_iqr  8 68293        30          0.150016              1.518862 1.380135e+06               782             43573
   pca90_current_features  3 93358        25          0.154831              1.943618 2.296759e+06                 1             71512
   pca90_current_features  4 93358        25          0.158950              1.987272 2.212929e+06              2178             66978
   pca90_current_features  5 93358        25          0.170593              1.492311 2.121398e+06                 1             69297
   pca90_current_features  6 93358        25          0.117410              1.808889 2.043130e+06              1428             59424
   pca90_current_features  7 93358        25          0.137621              1.780063 1.960346e+06              2191             53174
   pca90_current_features  8 93358        25          0.137076              1.534812 1.866487e+06                 1             53782
   pca95_current_features  3 93358        27          0.157952              2.377857 2.456160e+06              2469             69722
   pca95_current_features  4 93358        27          0.087056              2.091154 2.364608e+06              1428             67288
   pca95_current_features  5 93358        27          0.106204              1.740192 2.276407e+06                 1             64968
   pca95_current_features  6 93358        27          0.149013              1.426191 2.182495e+06                 1             69156
   pca95_current_features  7 93358        27          0.183437              1.475465 2.093916e+06                 1             62661
   pca95_current_features  8 93358        27          0.135835              1.686966 2.017576e+06                 1             51187
log_remove_outliers_pca90  3 71144        23          0.172075              2.260047 1.630994e+06              2064             53018
log_remove_outliers_pca90  4 71144        23          0.112828              2.019609 1.565878e+06              1325             50444
log_remove_outliers_pca90  5 71144        23          0.186475              1.755964 1.494930e+06              1274             49912
log_remove_outliers_pca90  6 71144        23          0.135178              2.048993 1.441038e+06              2065             39414
log_remove_outliers_pca90  7 71144        23          0.135059              1.736287 1.366069e+06              1325             41243
log_remove_outliers_pca90  8 71144        23          0.115732              1.432451 1.293818e+06               989             45005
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

Comparando variantes, a maior Silhouette apareceu em `log_remove_outliers_pca90`, com `k=5`, silhouette `0.186475` e Davies-Bouldin `1.755964`. Porem, essa variante nao e automaticamente a melhor decisao, porque o Davies-Bouldin ficou pior que a baseline.

A melhor alternativa equilibrada foi `pca95_current_features`, com `k=7`, silhouette `0.183437` e Davies-Bouldin `1.475465`. Ela melhora a separacao pelo Silhouette e tambem reduz o Davies-Bouldin em relacao a baseline atual, que ficou com silhouette `0.164850` e Davies-Bouldin `1.555237`.

Se o projeto fosse evoluir para uma proxima versao, eu priorizaria PCA preservando alta variancia, especialmente a configuracao de 95%, e testaria transformacoes logaritmicas nas variaveis monetarias com uma politica mais cuidadosa para outliers. Remover outliers por IQR de forma direta nao foi uma boa decisao isolada, porque descartou muitos clientes e piorou as metricas. A PCA e util para visualizacao e compressao, mas deve preservar variancia suficiente; usar apenas duas componentes melhora a leitura visual, nao necessariamente a qualidade real do modelo.

## Arquivos gerados
- `reports/data/outlier_diagnostics.csv`
- `reports/data/outlier_summary.csv`
- `reports/data/outlier_by_current_cluster.csv`
- `reports/data/dimensionality_experiment_details.csv`
- `reports/data/dimensionality_experiment_summary.csv`
- `reports/figures/outliers_feature_boxplots.png`
- `reports/figures/outliers_iqr_pct_by_feature.png`
- `reports/figures/outliers_pct_by_current_cluster.png`
- `reports/figures/dimensionality_pca_cumulative_variance.png`
- `reports/figures/dimensionality_variant_silhouette_comparison.png`
- `reports/figures/dimensionality_variant_davies_comparison.png`
