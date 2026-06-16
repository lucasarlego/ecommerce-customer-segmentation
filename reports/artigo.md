# Segmentacao de Clientes e Recomendacao de Produtos no E-commerce Brasileiro

**Autores:**
Fabio Seijii Ura — fabio.ura.24993@aluno.facape.br
João Pedro Jacó Leite — joao.j.leite.25336@aluno.facape.br
Lucas Arlégo Tavares Cavalcanti — lucas.cavalcanti.22623@aluno.facape.br
Maria Clara Marques Lins de Souza e Silva — maria.lins.25425@aluno.facape.br

**Disciplina:** Ciencia de Dados — Projeto AV2
**Dataset:** Brazilian E-Commerce Public Dataset by Olist

---

## Resumo

Este trabalho aplica a metodologia CRISP-DM ao dataset publico Olist para segmentar clientes de e-commerce e recomendar produtos dentro de cada segmento. A base conta com 96.096 clientes unicos, dos quais 96,88% realizaram apenas um pedido — restricao que inviabiliza collaborative filtering individual e motiva a abordagem por segmentos. O pipeline completo, desde a ingestao dos dados ate a API de recomendacao, esta containerizado e rastreado via MLflow (SQLite). Dois modelos de clustering foram avaliados: um baseline K-Means com k=8 (Silhouette 0,165) e um modelo melhorado com transformacao log1p sobre 5 features RFM-core, atingindo K-Means com k=5 e Silhouette 0,325 — melhora de 97% sobre o baseline. A API REST expoe endpoints de segmentacao individual, recomendacao individual, recomendacao por segmento e treinamento sob demanda. A validacao offline da recomendacao sobre 1.000 clientes resultou em Hit Rate@10 de 0,024.

---

## 1. Introducao

Sistemas de recomendacao em e-commerce geralmente dependem de historico suficiente de interacoes por usuario. No caso do dataset Olist — maior marketplace brasileiro entre 2016 e 2018 — a grande maioria dos clientes realizou apenas uma compra, tornando abordagens de filtragem colaborativa individual estatisticamente frageis. O problema de negocio proposto e: **como agrupar clientes por comportamento de compra e usar esses grupos para recomendar produtos relevantes?**

O objetivo deste trabalho e construir um pipeline completo de ciencia de dados que: (1) segmente clientes usando atributos RFM e perfil de categoria; (2) recomende produtos por similaridade entre clientes do mesmo segmento; e (3) exponha os resultados via API REST com monitoramento de drift e treinamento sob demanda.

A solucao beneficia a equipe de marketing, que pode direcionar campanhas por segmento via endpoint dedicado, e a plataforma, que pode personalizar a vitrine de produtos sem depender de historico individual extenso.

---

## 2. Dados

**Fonte:** Brazilian E-Commerce Public Dataset by Olist, disponivel no Kaggle (licenca CC BY-NC-SA 4.0). O conjunto e composto de 9 CSVs relacionais com informacoes de pedidos, itens, produtos, clientes, pagamentos, avaliacoes e geolocalizacao.

**Volume e periodo:** 99.441 pedidos, 96.096 clientes unicos, periodo de 2016-09-04 a 2018-10-17.

**Qualidade dos dados:** a tabela de clientes possui valores ausentes em campos de localizacao (< 1%). Pedidos cancelados ou sem entrega confirmada (2,98% do total) foram excluidos da modelagem. A base de geolocalizacao, com 1.000.163 linhas e duplicatas por CEP, foi analisada na EDA mas nao utilizada como feature de modelagem para evitar ruido. Nomes de produtos nao estao disponibilizados no dataset publico (foram anonimizados); produtos sao identificados por `product_id` e categoria.

**Achados EDA:**
- **96,95% dos clientes tem apenas 1 pedido** — principal restricao do dataset.
- Categoria mais comprada: `bed_bath_table`; estado com mais clientes: SP.
- Pagamento predominante: cartao de credito (73,9%).
- Review medio: 4,09 (escala 1–5); 97,02% dos pedidos entregues com sucesso.
- Valor mediano por pedido (preco + frete): R$ 105,29.

A distribuicao de frequencia de compras comprova a restricao estrutural do dataset: dos 95.420 clientes unicos com pedidos entregues, 92.507 (96,95%) realizaram exatamente 1 pedido. Apenas 2.673 clientes (2,80%) fizeram 2 pedidos, e menos de 0,25% fizeram 3 ou mais. Essa assimetria extrema torna inviavel a filtragem colaborativa individual e motiva a abordagem por segmentos adotada neste trabalho.

![Distribuicao de frequencia de compras por cliente — pizza e barras com percentuais](figures/purchase_frequency_distribution.png)

Essas descobertas motivaram a escolha do modelo de segmentacao em vez de collaborative filtering e guiaram a selecao de features.

![Evolucao mensal de pedidos](figures/orders_by_month.png)

![Top 20 categorias de produto mais vendidas](figures/top_categories.png)

![Distribuicao dos tipos de pagamento](figures/payment_types.png)

![Distribuicao das avaliacoes dos pedidos](figures/review_scores.png)

---

## 3. Metodologia

### 3.1 Preparacao dos dados

A base analitica foi construida por joins entre as tabelas `customers`, `orders`, `order_items` e `products`, com enriquecimento de reviews (media por pedido), pagamentos (modo de pagamento e soma) e traducao das categorias para ingles. Apenas pedidos com status `delivered` foram mantidos, resultando em 93.358 clientes unicos com pelo menos um pedido entregue.

### 3.2 Feature engineering

Para cada cliente (`customer_unique_id`) foram calculadas as seguintes features:

- **RFM:** `recency` (dias desde o ultimo pedido, calculado em relacao a data maxima do dataset + 1 dia), `frequency` (contagem de pedidos distintos), `monetary` (soma de preco + frete).
- **Perfil de categoria:** proporcao de itens comprados em cada uma das top 20 categorias do dataset (features esparsas).
- **Comportamento:** media de avaliacao (`avg_review_score`), razao frete/preco (`avg_freight_ratio`), one-hot do metodo de pagamento preferido.

O resultado final e uma matriz com 93.358 clientes e 30 features numericas.

### 3.3 Modelagem de clustering

Dois pipelines de clustering foram avaliados:

**Baseline:** features normalizadas com `StandardScaler` sobre todas as 30 features (incluindo proporcoes de categoria e pagamento). K-Means testado para k ∈ {3, 4, 5, 6, 7, 8}.

**Melhorado:** diagnosticou-se que as 25 features esparsas de categoria e pagamento diluem o sinal RFM nas distancias euclidianas, e que `monetary`, `recency` e `frequency` seguem distribuicoes com cauda longa (power-law). A solucao aplicou transformacao `log1p` nas tres features assimetricas seguida de `StandardScaler`, usando apenas as 5 features RFM-core (`recency`, `frequency`, `monetary`, `avg_review_score`, `avg_freight_ratio`). K-Means foi testado para k ∈ {3, ..., 12} e GaussianMixture para k ∈ {3, ..., 8}.

Todos os experimentos foram registrados no MLflow (backend SQLite). O criterio de selecao combinou Silhouette Score maximo com preferencia por maior k dentro de uma tolerancia de 0,005, desempatado pelo menor Davies-Bouldin.

### 3.4 Sistema de recomendacao

O recomendador usa `NearestNeighbors` com distancia de cosseno sobre a matriz de features normalizada. Para um cliente alvo: (1) identifica seu cluster; (2) busca os K vizinhos mais proximos **dentro do mesmo cluster**; (3) agrega os produtos comprados por esses vizinhos por frequencia; (4) remove produtos ja comprados pelo cliente; (5) retorna os top-N com score de popularidade.

Alem da recomendacao individual, o sistema expoe recomendacao em lote por segmento: retorna os produtos mais comprados por todos os clientes de um cluster, adequado para campanhas de marketing direcionadas.

**Fallback cold-start:** clientes sem historico recebem os produtos mais populares do dataset.

### 3.5 Validacao

A validacao offline seguiu o protocolo leave-one-out: para clientes com 2 ou mais pedidos (2.801 elegiveis), o ultimo pedido foi ocultado e verificado se aparecia nas recomendacoes. Foram avaliados 1.000 dos 2.801 clientes elegiveis. As metricas naturalmente baixas sao esperadas dado que 96,88% dos clientes tem apenas 1 pedido, limitando a base de validacao.

### 3.6 Deployment

A API foi implementada em FastAPI e expoe os seguintes endpoints:

| Endpoint | Metodo | Descricao |
|---|---|---|
| `/health` | GET | Status da API |
| `/segments` | GET | Lista todos os segmentos com contagem de clientes |
| `/segment/{customer_unique_id}` | GET | Segmento e rotulo de um cliente |
| `/recommend/{customer_unique_id}` | GET | Recomendacoes individuais por similaridade |
| `/recommend/segment/{cluster_id}` | GET | Recomendacoes em lote para um segmento |
| `/train` | POST | Dispara o pipeline de treinamento em background |
| `/train/status/{job_id}` | GET | Acompanha o progresso do treinamento |
| `/train` | GET | Lista todos os jobs de treinamento da sessao |

O sistema e containerizado via Docker (imagem `python:3.11-slim`) com volumes montados para dados brutos, processados e modelos, permitindo re-treinamento dentro do container. O pipeline completo e reproduzivel com `make install && make download && make run`.

---

## 4. Resultados

### 4.1 Clustering

**Baseline (30 features, StandardScaler):**

| k | Silhouette | Davies-Bouldin |
|---|-----------|---------------|
| 3 | 0,154 | 2,334 |
| 4 | 0,054 | 2,185 |
| 5 | 0,126 | 2,029 |
| 6 | 0,128 | 1,856 |
| 7 | 0,126 | 1,906 |
| **8** | **0,165** | **1,555** |

**Melhorado (5 features RFM-core, log1p + StandardScaler):**

| Modelo | k | Silhouette | Melhora vs. baseline |
|---|---|---|---|
| **K-Means** | **5** | **0,325** | **+97%** |

O modelo melhorado com k=5 dobrou o Silhouette Score em relacao ao baseline. Os 5 segmentos obtidos sao interpretaveis do ponto de vista de negocio:

| Cluster | Rotulo | Clientes |
|---|---|---|
| 0 | Compradores ocasionais | 17.577 |
| 1 | Clientes de alto valor inativos | 42.667 |
| 2 | Compradores recentes de baixo ticket | 14.561 |
| 3 | Clientes VIP recentes | 2.801 |
| 4 | Compradores ocasionais | 15.752 |

Destaque para o Cluster 3 (VIP, 2.801 clientes) — alta recencia, frequencia e ticket — e o Cluster 1 (alto valor inativo, 42.667 clientes) — candidatos prioritarios a campanhas de reativacao.

![Silhouette Score por numero de clusters k](figures/clustering_silhouette_by_k.png)

![Davies-Bouldin Index por numero de clusters k](figures/clustering_davies_bouldin_by_k.png)

![Tamanho de cada cluster (numero de clientes)](figures/clustering_cluster_sizes.png)

![Perfil normalizado dos segmentos — heatmap RFM](figures/clustering_segment_profile.png)

![Dispersao recency x monetary colorida por cluster](figures/clustering_recency_monetary_scatter.png)

![Projecao PCA 2D dos clusters de clientes](figures/clustering_pca_2d_clusters.png)

### 4.2 Recomendacao

| Metrica | Valor |
|---------|-------|
| Clientes elegiveis (2+ pedidos) | 2.801 |
| Clientes avaliados | 1.000 |
| Precision@10 | 0,0024 |
| Hit Rate@10 | 0,024 |

A Hit Rate de 2,4% indica que em aproximadamente 1 de cada 42 avaliados o produto oculto apareceu no top-10. O resultado e esperado para um dataset de baixa recorrencia; sistemas em producao com dados de sessao e cliques tipicamente alcancariam valores mais altos.

### 4.3 Monitoramento

A analise mensal de drift mostrou estabilidade nas distribuicoes de `recency` e `monetary` ao longo do periodo disponivel (2016–2018), sem evidencias de mudanca estrutural que exigisse re-treinamento dentro da janela de dados.

---

## 5. Conclusao e Trabalhos Futuros

O pipeline entrega uma solucao completa e reproduzivel para segmentacao e recomendacao dentro das restricoes do dataset Olist. O modelo melhorado com transformacao log1p sobre 5 features RFM-core atingiu Silhouette 0,325 — melhora de 97% sobre o baseline — e os 5 segmentos obtidos sao interpretaveis do ponto de vista de negocio. A API permite consultas individuais e em lote, alem de treinamento sob demanda via endpoint REST.

**Limitacoes:**
- A baixa recorrencia de compras (96,88% com 1 pedido) limita a validacao offline da recomendacao e a separacao dos clusters.
- O monitoramento atual e retroativo (mensal); em producao seria necessario monitoramento em tempo real com alertas automaticos.
- O recomendador nao usa dados de sessao, cliques ou impressoes, que seriam disponiveis em producao.
- Nomes de produtos nao estao disponiveis no dataset publico; produtos sao identificados por categoria e dimensoes fisicas.

**Trabalhos futuros:**
- Integrar dados de comportamento de sessao para enriquecer as features.
- Avaliar HDBSCAN ou modelos hierarquicos para lidar melhor com a concentracao de clientes de compra unica.
- Implementar re-treinamento automatico acionado por limiar de drift.
- Adicionar endpoint de feedback para validacao online das recomendacoes.
- Implementar autenticacao na API para uso em producao.

---

## Referencias

1. Olist. *Brazilian E-Commerce Public Dataset by Olist*. Kaggle, 2019. Disponivel em: https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce

2. MacQueen, J. *Some methods for classification and analysis of multivariate observations*. Proceedings of the Fifth Berkeley Symposium, 1967.

3. Cover, T.; Hart, P. *Nearest neighbor pattern classification*. IEEE Transactions on Information Theory, 13(1), 1967.

4. Abdi, H.; Williams, L. J. *Principal component analysis*. Wiley Interdisciplinary Reviews: Computational Statistics, 2010.

5. Pandas Development Team. *pandas: powerful Python data analysis toolkit*. Versao 2.x, 2024.

6. Pedregosa, F. et al. *Scikit-learn: Machine Learning in Python*. JMLR 12, 2011.

7. Chen, M. et al. *MLflow: A System for Machine Learning Lifecycle Management*. arXiv:2002.05635, 2020.

8. Ramirez, S. *FastAPI: Modern, fast (high-performance), web framework for building APIs with Python*. 2019.
