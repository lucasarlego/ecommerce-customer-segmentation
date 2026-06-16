# Segmentacao de Clientes e Recomendacao de Produtos — Olist

## Slide 1: Problema e Contexto de Negocio

**Quem se beneficia:** equipe de marketing do e-commerce Olist.

**Decisao suportada:** qual segmento de cliente abordar com qual campanha ou produto recomendado?

**Desafio:** o dataset Olist possui 96.096 clientes unicos, mas 96,88% deles realizaram apenas 1 pedido — collaborative filtering individual e fragil nesse cenario.

**Solucao proposta:** agrupar clientes por comportamento (RFM + preferencias de categoria) e recomendar produtos com base em similaridade dentro do mesmo segmento.

---

## Slide 2: Dados

**Fonte:** Brazilian E-Commerce Public Dataset by Olist (Kaggle, licenca CC BY-NC-SA 4.0)

**Volume:**
- 9 CSVs relacionais (clientes, pedidos, itens, produtos, reviews, pagamentos, geolocalicacao)
- 99.441 pedidos | 96.096 clientes unicos | periodo: 2016-09-04 a 2018-10-17

**Achados EDA mais relevantes:**
- 96,88% dos clientes com apenas 1 pedido → justifica abordagem por segmentos
- Categoria mais comprada: `bed_bath_table`; estado com mais clientes: SP (41,7%)
- Review medio: 4,09 | 96,7% dos pedidos entregues com sucesso

*(Figuras em `reports/figures/eda_*.png`)*

---

## Slide 3: Pipeline e Decisoes Tecnicas

**Pipeline (CRISP-DM):**
```
dados brutos → EDA → joins + limpeza → feature engineering → clustering → recomendador → API
```

**Features (30+ por cliente):**
- RFM: recency, frequency, monetary
- Proporcoes das top 20 categorias de produto
- Media de review, razao frete/preco, one-hot do pagamento preferido

**Modelo:** K-Means com StandardScaler — testado de k=3 a k=8, todos os runs rastreados no MLflow.

**Recomendador:** KNN com distancia de cosseno, vizinhos restritos ao mesmo segmento, validacao leave-one-out.

---

## Slide 4: Resultados

**Segmentacao:**
- Melhor k: **8** (Silhouette 0,165 | Davies-Bouldin 1,555)
- Separacao moderada — esperada dada a baixa recorrencia de compras
- Segmentos com rotulo de negocio: VIP recentes, alto valor inativo, compradores ocasionais, etc.

**Recomendacao (offline, 1.000 clientes avaliados):**
- Precision@10: 0,0068 | Hit Rate@10: 0,065
- Baseline adequado para dataset de baixa recorrencia; melhoria esperada com mais dados de comportamento

**Interpretacao de negocio:** o sistema identifica quem sao os clientes VIP e os inativos de alto valor — dois segmentos com estrategias de retencao opostas.

---

## Slide 5: Arquitetura de Producao

```
Kaggle CSV → src/main.py (pipeline) → models/*.joblib
                                            ↓
                                    FastAPI (:8000)
                                    ├── GET /health
                                    ├── GET /segment/{id}
                                    └── GET /recommend/{id}?top_n=10
                                            ↓
                                    Monitoramento mensal
                                    (drift de recency/monetary/frequency)
                                            ↓
                                    MLflow (reports/mlruns)
                                    6 experimentos | modelo registrado
```

**Reproducao em qualquer maquina:**
```bash
make install && make run && make api
# ou: docker build -t olist-seg . && docker run -p 8000:8000 olist-seg
```

**Proximo ciclo:** re-treinamento agendado ao detectar drift > 20% nas distribuicoes mensais.
