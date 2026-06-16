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

## Graficos e perguntas respondidas

### 1. Qual valor de k separa melhor os clientes segundo Silhouette?
![Silhouette Score por k](figures/clustering_silhouette_by_k.png)

O Silhouette Score mede o quanto os clientes ficam proximos do proprio cluster e distantes dos outros clusters. Valores maiores indicam melhor separacao relativa. Entre os testes de `k=3` a `k=8`, o melhor resultado foi `k=8`, com silhouette de 0.164850. O valor absoluto ainda e moderado, o que e esperado em dados reais de comportamento de compra, mas ele foi o melhor entre os candidatos testados.

### 2. Qual valor de k reduz melhor a sobreposicao entre clusters segundo Davies-Bouldin?
![Davies-Bouldin por k](figures/clustering_davies_bouldin_by_k.png)

O Davies-Bouldin Index avalia compactacao interna e separacao entre clusters. Nesse caso, valores menores sao melhores. O menor valor tambem ocorreu em `k=8`, com 1.555237. Isso reforca a escolha feita pelo Silhouette, porque as duas metricas apontaram para o mesmo `k`.

### 3. Como a inercia muda quando aumentamos k?
![Inercia por k](figures/clustering_inertia_by_k.png)

A inercia mede a soma das distancias internas aos centroides. Ela sempre tende a cair quando `k` aumenta, por isso nao deve ser usada sozinha. O grafico ajuda a verificar se existe um ganho muito forte em algum ponto especifico. Aqui a queda foi gradual, entao a decisao final precisou combinar inercia com Silhouette, Davies-Bouldin e interpretabilidade.

### 4. Os clusters ficaram balanceados?
![Tamanho dos clusters](figures/clustering_cluster_sizes.png)

Este grafico mostra quantos clientes ficaram em cada cluster. O cluster 2 concentra a maior parte dos clientes, enquanto ha clusters menores que capturam comportamentos mais especificos. Esse desbalanceamento e coerente com a EDA: a maioria dos clientes tem apenas um pedido, entao muitos perfis acabam parecidos em frequencia e recorrencia.

### 5. Como os clusters se diferenciam em RFM?
![Perfil relativo dos clusters](figures/clustering_segment_profile.png)

Este grafico compara `recency_mean`, `frequency_mean` e `monetary_mean` em escala normalizada entre clusters. Ele foi usado para apoiar a nomeacao dos segmentos. Por exemplo, clusters com menor recency e maior monetary sao mais proximos do comportamento de clientes recentes e valiosos; clusters com recency alta tendem a representar clientes mais antigos ou inativos.

### 6. Como os clientes se distribuem em Recency vs Monetary?
![Recency vs Monetary por cluster](figures/clustering_recency_monetary_scatter.png)

Este grafico mostra uma amostra dos clientes posicionados por recencia e valor monetario, coloridos pelo cluster. Ele ajuda a visualizar que a separacao nao e perfeitamente linear e que ha sobreposicao natural entre perfis. Isso explica por que as metricas de clustering nao sao muito altas, mas ainda existem grupos uteis para segmentacao e recomendacao.

### 7. Como visualizar os clusters em um plano cartesiano considerando todas as features?
![Clusters em plano cartesiano com PCA](figures/clustering_pca_2d_clusters.png)

Este grafico projeta as features normalizadas em duas dimensoes usando PCA. Cada ponto representa um cliente e a cor representa o cluster atribuido pelo K-Means. Diferente do grafico `Recency vs Monetary`, esta visualizacao considera todas as variaveis usadas no treinamento e resume a maior variacao possivel em dois eixos. Como e uma projecao 2D de um espaco com muitas features, alguma sobreposicao e esperada; ainda assim, o grafico ajuda a enxergar a separacao geral dos grupos em um plano cartesiano.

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
Os graficos mostram que a escolha de `k=8` nao veio de uma unica metrica isolada. O melhor Silhouette e o menor Davies-Bouldin ocorreram no mesmo ponto, enquanto a inercia continuou caindo de forma gradual, como esperado. Por isso, a escolha final considerou tambem a leitura dos perfis RFM dos segmentos.

O tamanho dos clusters mostra uma concentracao forte em um grupo principal, o que e consistente com a EDA: como 96.88% dos clientes fizeram apenas um pedido, muitos clientes possuem comportamento parecido em frequencia. Mesmo assim, os clusters menores ajudam a separar perfis mais especificos, principalmente em valor monetario, recencia, categoria e pagamento.

Os segmentos foram nomeados por comportamento relativo de recencia, frequencia e valor. Essa segmentacao alimenta diretamente a etapa de recomendacao, porque os vizinhos similares sao buscados dentro do mesmo cluster. Assim, a recomendacao evita comparar clientes com perfis muito diferentes e respeita a baixa recorrencia observada no dataset.

## Arquivos gerados
- `models/scaler.joblib`
- `models/kmeans.joblib`
- `models/feature_columns.joblib`
- `models/segment_labels.joblib`
- `models/customer_feature_matrix_scaled.npy`
- `data/processed/customer_segments.csv`
- `reports/clustering_experiments.csv`
- `reports/segment_summary.csv`
- `reports/figures/clustering_silhouette_by_k.png`
- `reports/figures/clustering_davies_bouldin_by_k.png`
- `reports/figures/clustering_inertia_by_k.png`
- `reports/figures/clustering_cluster_sizes.png`
- `reports/figures/clustering_segment_profile.png`
- `reports/figures/clustering_recency_monetary_scatter.png`
- `reports/figures/clustering_pca_2d_clusters.png`
