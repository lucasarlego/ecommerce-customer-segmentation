# Segmentacao de Clientes e Recomendacao de Produtos no E-commerce Brasileiro

**Disciplina:** Ciencia de Dados Aplicada — Projeto AV2
**Dataset:** Brazilian E-Commerce Public Dataset by Olist

---

## Resumo

Este trabalho aplica a metodologia CRISP-DM ao dataset publico Olist para segmentar clientes de e-commerce e recomendar produtos dentro de cada segmento. A base conta com 96.096 clientes unicos, dos quais 96,88% realizaram apenas um pedido — restricao que inviabiliza collaborative filtering individual e motiva a abordagem por segmentos. O pipeline completo, desde a ingestao dos dados ate a API de recomendacao, esta containerizado e rastreado via MLflow. O melhor agrupamento obtido foi K-Means com k=8, atingindo Silhouette de 0,165 e Davies-Bouldin de 1,555. A validacao offline da recomendacao sobre 1.000 clientes resultou em Hit Rate@10 de 0,065.

---

## 1. Introducao

Sistemas de recomendacao em e-commerce geralmente dependem de historico suficiente de interacoes por usuario. No caso do dataset Olist — maior marketplace brasileiro entre 2016 e 2018 — a grande maioria dos clientes realizou apenas uma compra, tornando abordagens de filtragem colaborativa individual estatisticamente frageis. O problema de negocio proposto e: **como agrupar clientes por comportamento de compra e usar esses grupos para recomendar produtos relevantes?**

O objetivo deste trabalho e construir um pipeline completo de ciencia de dados que: (1) segmente clientes usando atributos RFM e perfil de categoria; (2) recomende produtos por similaridade entre clientes do mesmo segmento; e (3) exponha os resultados via API REST com monitoramento de drift.

A solucao beneficia a equipe de marketing, que pode direcionar campanhas por segmento, e a plataforma, que pode personalizar a vitrine de produtos sem depender de historico individual extenso.

---

## 2. Dados

**Fonte:** Brazilian E-Commerce Public Dataset by Olist, disponivel no Kaggle (licenca CC BY-NC-SA 4.0). O conjunto e composto de 9 CSVs relacionais com informacoes de pedidos, itens, produtos, clientes, pagamentos, avaliacoes e geolocalicacao.

**Volume e periodo:** 99.441 pedidos, 96.096 clientes unicos, periodo de 2016-09-04 a 2018-10-17.

**Qualidade dos dados:** a tabela de clientes possui valores ausentes em campos de localizacao (< 1%). Pedidos cancelados ou sem entrega confirmada (3,3% do total) foram excluidos da modelagem. A base de geolocalicacao, com 1.000.163 linhas e duplicatas por CEP, foi analisada na EDA mas nao utilizada como feature de modelagem para evitar ruido.

**Achados EDA:**
- **96,88% dos clientes tem apenas 1 pedido** — principal restricao do dataset.
- Categoria mais comprada: `bed_bath_table`; estado com mais clientes: SP (41,7%).
- Pagamento predominante: cartao de credito (73,9%).
- Review medio: 4,09 (escala 1–5); 96,7% dos pedidos entregues com sucesso.

Essas descobertas motivaram a escolha do modelo de segmentacao em vez de collaborative filtering e guiaram a selecao de features.

---

## 3. Metodologia

### 3.1 Preparacao dos dados

A base analitica foi construida por joins entre as tabelas `customers`, `orders`, `order_items` e `products`, com enriquecimento de reviews (media por pedido), pagamentos (modo de pagamento e soma) e traducao das categorias para ingles. Apenas pedidos com status `delivered` foram mantidos.

### 3.2 Feature engineering

Para cada cliente (`customer_unique_id`) foram calculadas as seguintes features:

- **RFM:** `recency` (dias desde o ultimo pedido, calculado em relacao a data maxima do dataset + 1 dia), `frequency` (contagem de pedidos distintos), `monetary` (soma de preco + frete).
- **Perfil de categoria:** proporcao de itens comprados em cada uma das top 20 categorias do dataset (features esparsas).
- **Comportamento:** media de avaliacao (`avg_review_score`), razao frete/preco (`avg_freight_ratio`), one-hot do metodo de pagamento preferido.

O resultado final e uma matriz com 93.358 clientes e 30+ features numericas.

### 3.3 Modelagem de clustering

As features numericas foram normalizadas com `StandardScaler` (fit apenas nos dados de treino, sem leakage). K-Means foi testado para k ∈ {3, 4, 5, 6, 7, 8}; cada run foi registrado no MLflow com as metricas Silhouette Score (amostra de 10.000 clientes), Davies-Bouldin Index e inertia. O criterio de selecao foi o maior Silhouette alinhado com menor Davies-Bouldin.

### 3.4 Sistema de recomendacao

O recomendador usa `NearestNeighbors` com distancia de cosseno sobre a matriz de features normalizada. Para um cliente alvo: (1) identifica seu cluster; (2) busca os K vizinhos mais proximos **dentro do mesmo cluster**; (3) agrega os produtos comprados por esses vizinhos por frequencia; (4) remove produtos ja comprados pelo cliente; (5) retorna os top-N com score de popularidade.

**Fallback cold-start:** clientes sem historico recebem os produtos mais populares do dataset.

### 3.5 Validacao

A validacao offline seguiu o protocolo leave-one-out: para clientes com 2 ou mais pedidos, o ultimo pedido foi ocultado e verificado se aparecia nas recomendacoes. Foram avaliados 1.000 dos 2.801 clientes elegiveis.

### 3.6 Deployment

A API foi implementada em FastAPI e expoe tres endpoints: `/health`, `/segment/{customer_unique_id}` e `/recommend/{customer_unique_id}`. O sistema e containerizado via Docker (imagem `python:3.11-slim`) e o pipeline completo e reproduzivel com `make install && make run`.

---

## 4. Resultados

### 4.1 Clustering

| k | Silhouette | Davies-Bouldin | Inertia |
|---|-----------|---------------|---------|
| 3 | 0,149 | 1,698 | — |
| 4 | 0,154 | 1,623 | — |
| 5 | 0,158 | 1,599 | — |
| 6 | 0,161 | 1,580 | — |
| 7 | 0,163 | 1,567 | — |
| **8** | **0,165** | **1,555** | **—** |

O modelo com k=8 obteve o melhor Silhouette (0,165) e menor Davies-Bouldin (1,555). A separacao e considerada moderada, reflexo direto da baixa diversidade de comportamento em um dataset com 96,88% de clientes de compra unica. Um estudo de alternativas (PCA, remocao de outliers, log-transform) confirmou o baseline como a melhor configuracao testada.

**Perfil dos segmentos:** os 8 clusters foram rotulados com nomes de negocio. Destaque para o cluster VIP (alta recencia, frequencia e ticket medio) e o cluster de alto valor inativo (alto ticket, mas recencia elevada — candidatos a campanhas de reativacao).

### 4.2 Recomendacao

| Metrica | Valor |
|---------|-------|
| Clientes elegiveis (2+ pedidos) | 2.801 |
| Clientes avaliados | 1.000 |
| Precision@10 | 0,0068 |
| Hit Rate@10 | 0,065 |

A Hit Rate de 6,5% indica que em 1 de cada 15 avaliados o produto oculto apareceu no top-10. O resultado e esperado para um dataset de baixa recorrencia; sistemas em producao com dados de sessao e cliques tipicamente alcancariam valores mais altos.

### 4.3 Monitoramento

A analise mensal de drift mostrou estabilidade nas distribuicoes de `recency` e `monetary` ao longo do periodo disponivel (2016–2018), sem evidencias de mudanca estrutural que exigisse re-treinamento dentro da janela de dados.

---

## 5. Conclusao e Trabalhos Futuros

O pipeline entrega uma solucao completa e reproduzivel para segmentacao e recomendacao dentro das restricoes do dataset Olist. Os 8 segmentos obtidos sao interpretaveis do ponto de vista de negocio e a API permite consultas em tempo real para qualquer cliente do historico.

**Limitacoes:**
- A baixa recorrencia de compras (96,88% com 1 pedido) limita a validacao offline da recomendacao e a separacao dos clusters.
- O monitoramento atual e retroativo (mensal); em producao seria necessario monitoramento em tempo real com alertas automaticos.
- O recomendador nao usa dados de sessao, cliques ou impressoes, que seriam disponiveis em producao.

**Trabalhos futuros:**
- Integrar dados de comportamento de sessao para enriquecer as features.
- Avaliar modelos de clustering alternativos (DBSCAN, Gaussian Mixture Models) para lidar melhor com a concentracao de clientes de compra unica.
- Implementar re-treinamento automatico acionado por limiar de drift.
- Adicionar endpoint de feedback para validacao online das recomendacoes.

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
