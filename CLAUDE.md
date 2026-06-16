# Contexto do Projeto — AV2 Ciência de Dados Aplicada

## Objetivo
Projeto acadêmico da disciplina Ciência de Dados Aplicada (Faculdade de Petrolina).
Seguimos a metodologia CRISP-DM completa.

O projeto consiste em:
1. Segmentar clientes do e-commerce Olist usando RFM + clustering não supervisionado
2. Recomendar produtos com base em similaridade entre clientes do mesmo segmento
   (abordagem escolhida porque a maioria dos clientes Olist tem apenas 1 pedido,
   tornando collaborative filtering individual inviável)

## Dataset
Brazilian E-Commerce Public Dataset by Olist (Kaggle).
9 CSVs relacionais com dados reais de 2016–2018.

Tabelas disponíveis (todas na pasta data/raw/):
- olist_customers_dataset.csv         → customer_id, customer_unique_id, estado, cidade
- olist_orders_dataset.csv            → order_id, customer_id, status, timestamps
- olist_order_items_dataset.csv       → order_id, product_id, seller_id, price, freight_value
- olist_order_payments_dataset.csv    → order_id, payment_type, payment_value
- olist_order_reviews_dataset.csv     → order_id, review_score
- olist_products_dataset.csv          → product_id, category_name, dimensões e peso
- product_category_name_translation.csv → tradução PT→EN das categorias
- olist_sellers_dataset.csv           → seller_id, estado
- olist_geolocation_dataset.csv       → CEP, lat, lon (usar com cautela, ~1M linhas)

Chave de junção principal:
  customers → orders → order_items → products
  via: customer_id → order_id → product_id

Atenção: usar customer_unique_id (não customer_id) para identificar clientes únicos,
pois um mesmo cliente pode ter customer_ids diferentes em pedidos distintos.

## Estrutura do Repositório
project-root/
├── data/
│   ├── raw/          ← CSVs originais (não versionar no git, só scripts de download)
│   └── processed/    ← features engenheiradas, prontas para modelagem
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   ├── 03_clustering.ipynb
│   └── 04_recommendation.ipynb
├── src/
│   ├── data/
│   │   └── make_dataset.py     ← joins e limpeza
│   ├── features/
│   │   └── build_features.py   ← RFM + features de categoria
│   ├── models/
│   │   ├── clustering.py       ← treino e avaliação dos clusters
│   │   └── recommender.py      ← lógica de recomendação por similaridade
│   └── api/
│       └── app.py              ← FastAPI: recebe customer_unique_id, retorna segmento + recomendações
├── models/                     ← artefatos serializados (scaler, kmeans, matriz de similaridade)
├── reports/                    ← artigo.pdf e slides.pdf
├── Dockerfile
├── pyproject.toml
├── Makefile
└── README.md

## Pipeline de Modelagem

### Etapa 1 — Feature Engineering (RFM + perfil de categoria)
Construir uma tabela com uma linha por customer_unique_id contendo:

RFM:
- recency:   dias desde o último pedido (referência: última data do dataset)
- frequency: número de pedidos distintos
- monetary:  valor total gasto (sum de price + freight_value)

Perfil de categoria:
- Para cada categoria de produto (traduzida para EN), calcular a proporção
  de itens comprados naquela categoria pelo cliente
  Ex: electronics: 0.6, sports_leisure: 0.4
- Usar apenas as top N categorias mais frequentes no dataset (sugestão: top 20)
  para evitar esparsidade extrema

Outras features opcionais:
- avg_review_score: média das avaliações dadas pelo cliente
- preferred_payment_type: one-hot encoding do método de pagamento mais usado
- avg_freight_ratio: frete médio / preço médio (proxy de distância/região)

### Etapa 2 — Clustering (Segmentação)
- Normalizar todas as features com StandardScaler
- Salvar o scaler junto com o modelo (nunca re-fittar no teste)
- Testar K-Means com k de 3 a 8
- Selecionar k pelo Silhouette Score + interpretabilidade dos segmentos
- Registrar todos os experimentos no MLflow (parametros, métricas, artefatos)
- Nomear os segmentos com labels de negócio após análise
  Ex: "Clientes VIP recentes", "Compradores ocasionais de eletrônicos", etc.

### Etapa 3 — Recomendação por Similaridade
Estratégia:
1. Para um cliente-alvo, identificar seu segmento (cluster)
2. Dentro do mesmo segmento, encontrar os K vizinhos mais similares
   usando distância de cosseno sobre as features normalizadas
3. Agregar os produtos mais comprados por esses vizinhos
4. Filtrar os produtos que o cliente-alvo já comprou
5. Retornar os top-N produtos recomendados (com categoria e score)

Implementação sugerida:
- sklearn NearestNeighbors com metric='cosine'
- Persistir a matriz de features normalizadas e o modelo KNN em models/
- Tratar cold-start: clientes fora do dataset retornam os top produtos do segmento
  mais próximo (fallback por região ou categoria mais popular)

### Etapa 4 — API (Deployment)
FastAPI com dois endpoints:
- GET /segment/{customer_unique_id}      → retorna cluster_id e label do segmento
- GET /recommend/{customer_unique_id}    → retorna lista de produtos recomendados

### Etapa 5 — Monitoramento
- MLflow: registrar ao menos 5 runs de clustering com diferentes k e métricas
- Evidently AI ou script customizado: relatório de distribuição das features
  para detectar data drift (comparar distribuição de recency/monetary entre meses)

## Restrições e Boas Práticas
- Nunca aplicar fit_transform nos dados de teste ou fora do pipeline correto
- Serializar SEMPRE o scaler junto com o modelo (joblib ou pickle)
- Commits atômicos com mensagens claras (feat:, fix:, data:, docs:)
- Variáveis de ambiente em .env (não commitar)
- Versão Python: 3.11
- Bibliotecas principais: pandas, scikit-learn, fastapi, uvicorn, mlflow, joblib
- Gerenciamento de dependências via pyproject.toml

## Métricas de Avaliação
- Clustering: Silhouette Score, Davies-Bouldin Index, interpretabilidade dos segmentos
- Recomendação: Precision@K e Hit Rate (validação offline: esconder último pedido
  de clientes com 2+ pedidos e testar se aparece na recomendação)

## Observação sobre o Dataset
A maioria dos clientes tem apenas 1 pedido. Por isso, a recomendação é baseada
em similaridade entre clientes do mesmo segmento, não em histórico individual.
Clientes com 2+ pedidos (minoria) podem ser usados para validação offline
do sistema de recomendação (estratégia leave-one-out).