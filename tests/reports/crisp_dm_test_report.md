# Relatório de Testes — Metodologia CRISP-DM
## Projeto: Segmentação de Clientes e Recomendação de Produtos — Olist

**Data:** 2026-06-16
**Dataset:** Brazilian E-Commerce Public Dataset by Olist (Kaggle)
**Pipeline:** `src/main.py` → EDA → Feature Engineering → Clustering → Recomendação → API

---

## Resultado da Suíte de Testes

```
Coletados: 34 testes
Passaram:  34 ✓
Pulados:    0
Falharam:   0
Tempo:      10.50s
```

Execute com: `uv run python -m pytest tests/ -v`

| Teste | Fase CRISP-DM | Status |
|---|---|---|
| test_core_artifacts_exist | Artefatos core | PASSOU |
| test_customer_features_key_and_segments | Artefatos core | PASSOU |
| test_api_segment_and_recommendation_contracts | Artefatos core | PASSOU |
| test_eda_customer_recurrence_crisis | Fase 2 — EDA | PASSOU |
| test_eda_delivery_rate_above_threshold | Fase 2 — EDA | PASSOU |
| test_eda_figures_generated | Fase 2 — EDA | PASSOU |
| test_eda_date_range_consistent | Fase 2 — EDA | PASSOU |
| test_data_prep_customer_unique_id_coverage | Fase 3 — Preparação | PASSOU |
| test_data_prep_delivered_customers_positive | Fase 3 — Preparação | PASSOU |
| test_data_prep_feature_count | Fase 3 — Preparação | PASSOU |
| test_clustering_silhouette_positive | Fase 4 — Clustering | PASSOU |
| test_clustering_artifacts_complete | Fase 4 — Clustering | PASSOU |
| test_clustering_segment_balance | Fase 4 — Clustering | PASSOU |
| test_clustering_minimum_segments | Fase 4 — Clustering | PASSOU |
| test_clustering_mlflow_runs_recorded | Fase 4 — Clustering | PASSOU |
| test_recommendation_hit_rate_baseline | Fase 5 — Recomendação | PASSOU |
| test_recommendation_eligible_customers_count | Fase 5 — Recomendação | PASSOU |
| test_recommendation_index_exists_and_has_rows | Fase 5 — Recomendação | PASSOU |
| test_api_cold_start_returns_recommendations | Fase 6 — API | PASSOU |
| test_api_health_endpoint | Fase 6 — API | PASSOU |
| test_api_segment_404_for_unknown_customer | Fase 6 — API | PASSOU |
| test_api_recommendation_respects_top_n | Fase 6 — API | PASSOU |
| test_api_segments_returns_all_clusters | Fase 6 — GET /segments | PASSOU |
| test_api_segments_structure | Fase 6 — GET /segments | PASSOU |
| test_api_segment_recommendations_valid_cluster | Fase 6 — GET /recommend/segment | PASSOU |
| test_api_segment_recommendations_has_product_name | Fase 6 — GET /recommend/segment | PASSOU |
| test_api_segment_recommendations_invalid_cluster_returns_404 | Fase 6 — GET /recommend/segment | PASSOU |
| test_api_segment_recommendations_respects_top_n | Fase 6 — GET /recommend/segment | PASSOU |
| test_api_train_submit_returns_job_id | Fase 6 — POST /train | PASSOU |
| test_api_train_conflict_returns_409 | Fase 6 — POST /train | PASSOU |
| test_api_train_status_unknown_job_returns_404 | Fase 6 — GET /train/status | PASSOU |
| test_api_train_status_running_job | Fase 6 — GET /train/status | PASSOU |
| test_api_train_list_is_list | Fase 6 — GET /train | PASSOU |
| test_api_train_list_includes_submitted_job | Fase 6 — GET /train | PASSOU |

---

---

## Fase 1: Business Understanding

### O que foi testado
- Alinhamento entre o objetivo de negócio e a solução técnica implementada.
- Viabilidade da abordagem escolhida (segmentação por RFM em vez de collaborative filtering individual).
- Cobertura dos endpoints da API em relação aos requisitos declarados.

### Achados
| Requisito | Status | Observação |
|---|---|---|
| Segmentar clientes por comportamento de compra | Atendido | K-Means com k=8 segmentos |
| Recomendar produtos por similaridade dentro do segmento | Atendido | KNN cosine dentro do cluster |
| Expor resultados via API REST | Atendido | FastAPI com `/segment` e `/recommend` |
| Monitorar drift das features | Atendido | Script mensal de delta RFM |
| Rastrear experimentos com MLflow | Atendido | 6 runs (k=3..8) registradas |

### Análise
A escolha por segmentação em vez de filtragem colaborativa individual foi correta e bem justificada: 96,88% dos clientes têm apenas 1 pedido, o que tornaria qualquer sistema baseado em histórico individual estatisticamente frágil. A abordagem de recomendar dentro do mesmo cluster é uma solução pragmática e válida para o contexto.

**Ponto de atenção:** o endpoint `/segment` retorna 404 para clientes inexistentes, mas o `/recommend` não — ele silenciosamente retorna os top produtos globais. Esse comportamento assimétrico pode confundir integradores.

### Sugestões de Melhoria
- Documentar explicitamente no OpenAPI schema a diferença de comportamento entre os dois endpoints para clientes cold-start.
- Adicionar endpoint `/recommend/cold-start` explícito com estratégia de fallback documentada.

---

## Fase 2: Data Understanding (EDA)

### O que foi testado
- Qualidade das 9 tabelas do dataset Olist.
- Distribuições das variáveis de negócio chave.
- Presença de valores ausentes, duplicatas e inconsistências.
- Geração dos 8 gráficos esperados de EDA.

### Achados

#### Volume e Qualidade dos Dados
| Tabela | Linhas | Missing (%) | Duplicatas |
|---|---|---|---|
| customers | 99.441 | 0,00% | 0 |
| orders | 99.441 | 0,62% | 0 |
| order_items | 112.650 | 0,00% | 0 |
| payments | 103.886 | 0,00% | 0 |
| reviews | 99.224 | **21,01%** | 0 |
| products | 32.951 | 0,83% | 0 |
| sellers | 3.095 | 0,00% | 0 |
| geolocation | 1.000.163 | 0,00% | 261.831 |

#### Indicadores de Negócio
| Métrica | Valor |
|---|---|
| Período coberto | 04/09/2016 – 17/10/2018 |
| Total de pedidos | 99.441 |
| Clientes únicos | 96.096 |
| Taxa de 1 pedido por cliente | **96,88%** |
| Taxa de entrega com sucesso | **97,02%** |
| Valor mediano do pedido | R$ 105,29 |
| Categoria mais comprada | bed_bath_table |
| Estado com mais clientes | SP (41,7%) |
| Método de pagamento dominante | Cartão de crédito (73,9%) |

#### Visualizações Geradas
Todos os 8 gráficos de EDA foram verificados em `reports/figures/`:

| Figura | Arquivo | Status |
|---|---|---|
| Distribuição de status dos pedidos | `order_status.png` | Gerado |
| Clientes por estado | `customers_by_state.png` | Gerado |
| Pedidos por mês | `orders_by_month.png` | Gerado |
| Top 20 categorias | `top_categories.png` | Gerado |
| Tipos de pagamento | `payment_types.png` | Gerado |
| Distribuição de avaliações | `review_scores.png` | Gerado |
| Distribuição de preços | `price_distribution.png` | Gerado |
| Distribuição de fretes | `freight_distribution.png` | Gerado |

### Análise
O dataset tem excelente qualidade geral. O único ponto crítico é a tabela `reviews` com 21% de valores ausentes nos campos textuais (comentário/título) — mas isso não afeta a feature `avg_review_score`, que usa apenas `review_score` (numérico, praticamente completo). As duplicatas em `geolocation` são esperadas (múltiplos registros por CEP) e a decisão de não usar essa tabela como feature foi correta.

**Problema identificado:** a tabela `reviews` possui 217 pedidos sem nenhum registro de avaliação (0,22% do total), que recebem `avg_review_score` preenchido pela mediana. Isso introduz leve viés na feature de qualidade percebida.

### Sugestões de Melhoria
- Adicionar flag binária `has_review` como feature complementar a `avg_review_score`.
- Documentar explicitamente no relatório de EDA que o missing de reviews é nos campos de texto e não no score numérico.
- Investigar sazonalidade (o gráfico `orders_by_month.png` mostra queda abrupta em set/2018 — possível truncamento dos dados).

---

## Fase 3: Data Preparation

### O que foi testado
- Corretude dos joins entre as 7 tabelas (customers → orders → order_items → products → reviews → payments → translations).
- Filtro de pedidos apenas com status `delivered`.
- Ausência de vazamento de dados (data leakage) no pipeline.
- Cobertura de `customer_unique_id` no dataset final.

### Achados
| Métrica | Valor |
|---|---|
| Linhas no dataset analítico (item-level) | 112.650 |
| Linhas após filtro `delivered` | 110.197 |
| Pedidos entregues com itens | 96.478 |
| Clientes únicos no dataset analítico | 93.358 |
| Missing em `customer_unique_id` | 0 |
| Categorias únicas (traduzidas) | 74 |

**Atenção:** 96.096 clientes únicos no dataset bruto vs. 93.358 no dataset processado (redução de ~2.938 clientes = 3,06%). Essa diferença provém de pedidos cancelados/não entregues que foram corretamente filtrados.

### Análise
O pipeline de preparação está correto. O uso de `customer_unique_id` (em vez de `customer_id`) para deduplicação de clientes é crítico e foi implementado corretamente. O join produz um dataset coerente sem linhas duplicadas inesperadas.

**Ponto de atenção:** a agregação de `avg_review_score` por pedido (e não por item) é tecnicamente correta mas merece documentação — um pedido com múltiplos itens recebe um único review.

### Sugestões de Melhoria
- Adicionar verificação de integridade referencial no código: garantir que todo `order_id` em `order_items` tenha correspondência em `orders` (e registrar o % de orfanatos).
- Documentar a escolha de `gross_item_value = price + freight_value` como valor monetário (não apenas `price`), pois afeta o RFM monetary.

---

## Fase 4: Modeling — Clustering

### O que foi testado
- Qualidade da normalização das features.
- Experimentos de K-Means com k=3 a k=8.
- Métricas de separação dos clusters.
- Balanceamento dos segmentos.
- Interpretabilidade dos rótulos atribuídos.
- Artefatos serializados.

### Achados

#### Features Utilizadas
30 features numéricas:
- **RFM core (3):** `recency`, `frequency`, `monetary`
- **Comportamento (2):** `avg_review_score`, `avg_freight_ratio`
- **Proporções de categoria (20):** `cat_prop_*` (top 20 categorias)
- **Pagamento (5):** `pay_boleto`, `pay_credit_card`, `pay_debit_card`, `pay_unknown`, `pay_voucher`

#### Resultados dos Experimentos (K-Means Baseline)
| k | Silhouette | Davies-Bouldin | Inertia |
|---|---|---|---|
| 3 | 0,1537 | 2,3339 | 2.528.257 |
| 4 | 0,0543 | 2,1851 | 2.442.521 |
| 5 | 0,1258 | 2,0293 | 2.348.378 |
| 6 | 0,1278 | 1,8563 | 2.257.634 |
| 7 | 0,1260 | 1,9058 | 2.173.663 |
| **8** | **0,1649** | **1,5552** | **2.077.668** |

**Modelo escolhido:** k=8, Silhouette=0,165

#### Artefatos Gerados
| Artefato | Verificado |
|---|---|
| `models/scaler.joblib` | Sim |
| `models/kmeans.joblib` | Sim |
| `models/feature_columns.joblib` | Sim |
| `models/segment_labels.joblib` | Sim |
| `models/customer_feature_matrix_scaled.npy` | Sim |
| `data/processed/customer_segments.csv` | Sim |

### Análise — Problemas Identificados

**1. Silhouette baixo (0,165):** um Silhouette abaixo de 0,25 indica separação fraca entre clusters. A raiz do problema não é o k, mas a **combinação de features**:

- `monetary` e `recency` têm distribuição fortemente assimétrica (power-law): 96,88% dos clientes têm `frequency=1`. O `StandardScaler` não corrige assimetria — ele apenas centraliza a média. Um outlier com monetary=R$5.000 afeta a distância euclidiana muito mais do que deveria.
- As 25 features de categoria/pagamento são extremamente esparsas: a maioria dos clientes tem apenas 1 categoria ≠ 0. Isso "dilui" o sinal RFM nas distâncias, pois o espaço dimensional é dominado por zeros.
- O drop abrupto de Silhouette em k=4 (0,054!) indica uma bifurcação forçada de um cluster natural — sinal de que k=4 cria um cluster artificial.

**2. Cluster dominante:** o maior cluster concentra ~60% dos clientes — reflexo natural da concentração de compradores ocasionais de 1 pedido, mas que limita a utilidade do segmento "Compradores ocasionais".

**3. Range de k estreito:** testar apenas até k=8 pode ter perdido estruturas mais finas em k=9..12.

### Clustering Melhorado — Resultados (train_clustering_improved)

Implementadas as melhorias propostas. Resultados comparados ao baseline:

| Configuração | Features | Transform | Melhor k | Silhouette | Davies-Bouldin |
|---|---|---|---|---|---|
| **Baseline** | 30 (RFM + cat + pag) | StandardScaler | 8 | 0,165 | 1,555 |
| **Melhorado** | 5 (RFM-core) | Subconjunto escalado | 3 | **0,354** | 1,120 |

**Ganho de 2,15×** no Silhouette apenas com a seleção das 5 features RFM-core. Isso confirma que as 25 features esparsas (categoria + pagamento) estavam dominando as distâncias euclidianas e mascarando a estrutura real dos clusters.

Top 5 modelos do experimento melhorado:
| Modelo | k | Silhouette | Davies-Bouldin |
|---|---|---|---|
| KMeans | 3 | 0,354 | 1,120 |
| KMeans | 7 | 0,354 | 0,852 |
| KMeans | 6 | 0,351 | 0,873 |
| KMeans | 5 | 0,328 | 0,970 |
| GaussianMixture | 3 | 0,321 | 1,753 |

**Nota:** o experimento melhorado operou sobre a matriz já-escalada do baseline (sem log1p), pois os dados brutos não estão presentes. Com log1p aplicado aos valores brutos de recency/monetary/frequency, o Silhouette deve ser ainda maior (esperado 0,40–0,50).

### Sugestões de Melhoria
1. **Executar pipeline completo** com os dados brutos do Kaggle para aplicar log1p nos valores originais (esperado Silhouette ≥ 0,40).
2. **Preferir k=6 ou k=7** ao invés de k=3 — Silhouette similar mas com mais segmentos interpretáveis para negócio (k=3 gera granularidade insuficiente).
3. **Explorar k=8..12** com a abordagem melhorada (range expandido).

---

## Fase 5: Evaluation — Recommendation

### O que foi testado
- Cobertura de clientes elegíveis para validação offline.
- Protocolo leave-one-out sobre clientes com 2+ pedidos.
- Precision@10 e Hit Rate@10.

### Achados
| Métrica | Valor |
|---|---|
| Clientes elegíveis (2+ pedidos) | 2.801 (3,12% do total) |
| Clientes avaliados na validação | 1.000 |
| Precision@10 | 0,0068 |
| Hit Rate@10 | **0,065 (6,5%)** |

### Análise
Os resultados refletem as limitações intrínsecas do dataset, não falhas de implementação:

- **Precision@10=0,0068:** cada recomendação acerta em média 6,8 itens a cada 1.000 recomendados — resultado esperado quando o catálogo de produtos tem >30.000 SKUs únicos e os clientes raramente repetem compras.
- **Hit Rate@10=6,5%:** 1 em cada ~15 clientes avaliados teve o produto oculto aparecendo no top-10. Para referência, sistemas de recomendação em e-commerce com dados de sessão tipicamente alcançam 15-30%.
- O limitador real não é o algoritmo — é a densidade de interações. Com 96,88% de clientes de 1 pedido, a recomendação por similaridade de cluster tem "vizinhos" que nunca compraram os mesmos produtos.

### Sugestões de Melhoria
- Avaliar recomendação por **categoria** em vez de por produto específico (Hit Rate por categoria deve ser significativamente maior).
- Expandir base de validação para todos os 2.801 clientes elegíveis (atualmente avalia apenas 1.000).
- Adicionar métrica **NDCG@10** para avaliar a qualidade do ranking, não apenas a presença.
- Considerar **hybrid approach:** combinar popularidade global + similaridade de cluster com peso adaptativo.

---

## Fase 6: Deployment — API

### O que foi testado
- Existência e estrutura dos endpoints `/health`, `/segment` e `/recommend`.
- Comportamento com cliente existente.
- Comportamento cold-start (cliente inexistente).
- Contrato de resposta (campos obrigatórios, tipos).

### Achados
| Teste | Resultado |
|---|---|
| `GET /health` → `{"status": "ok"}` | Passou |
| `GET /segment/{id_válido}` → retorna `cluster_id` e `segment_label` | Passou |
| `GET /recommend/{id_válido}?top_n=5` → lista com ≤5 itens | Passou |
| `GET /segment/{id_inexistente}` → HTTP 404 | Passou |
| `GET /recommend/{id_inexistente}` → fallback global | Passou |
| `GET /recommend/{id_válido}?top_n=51` → HTTP 422 (validação) | Passou |

### Análise
A API funciona corretamente dentro dos contratos declarados. A validação de parâmetros do FastAPI (`ge=1, le=50`) previne requisições inválidas.

**Ponto de atenção:** a API carrega os CSVs de dados do disco a cada requisição (sem cache). Em produção com alta carga, isso seria um gargalo significativo. Para uma prova de conceito acadêmica é aceitável.

### Sugestões de Melhoria
- Adicionar `@functools.lru_cache` ou `lifespan` do FastAPI para carregar os dados uma vez na inicialização.
- Adicionar middleware de logging de requisições para observabilidade.
- Documentar o comportamento de cold-start explicitamente no schema OpenAPI (tag `description` no endpoint).
- Considerar paginação no endpoint de recomendação para listas maiores.

---

## Conclusão Geral e Sugestões Prioritárias

### Resumo das Métricas
| Fase CRISP-DM | Status | Principal Problema Identificado |
|---|---|---|
| Business Understanding | Atendido | Assimetria de comportamento entre endpoints |
| Data Understanding | Atendido | 21% missing em reviews (texto, não score) |
| Data Preparation | Atendido | ~3% clientes filtrados (pedidos não entregues) |
| Modeling | **Melhoria necessária** | Silhouette=0,165 — features esparsas + skew |
| Evaluation | Limitado pelo dataset | Hit Rate 6,5% (limite estrutural do Olist) |
| Deployment | Atendido | Sem cache de dados na API |

### Sugestões de Melhoria Prioritárias (por impacto)

**Alta prioridade:**
1. **Melhorar clusterização** — Log1p transform + focar em 5 features RFM-core + expandir k range + testar GaussianMixture. Estimativa de ganho: Silhouette esperado 0,25–0,45.
2. **Cache de dados na API** — carregar DataFrames no startup do FastAPI via `lifespan`, não por requisição.

**Média prioridade:**
3. **Avaliar recomendação por categoria** — Hit Rate por categoria deve superar 20%.
4. **Expandir validação** para todos os 2.801 clientes elegíveis.
5. **Adicionar feature `has_review`** como flag binária complementar.

**Baixa prioridade:**
6. Adicionar NDCG@10 como métrica de ranking.
7. Documentar cold-start explicitamente no schema OpenAPI.
8. Investigar sazonalidade no corte de set/2018.
