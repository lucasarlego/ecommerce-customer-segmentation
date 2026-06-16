# Ecommerce Customer Segmentation

Projeto academico de Ciencia de Dados Aplicada (AV2) usando CRISP-DM completo sobre o dataset publico Brazilian E-Commerce Public Dataset by Olist.

**Objetivo:** segmentar 96.096 clientes com RFM + clustering nao supervisionado e recomendar produtos por similaridade dentro de cada segmento, expondo os resultados via API REST.

**Resultado principal:** clustering melhorado com log1p + 5 features RFM-core atingiu K-Means k=5, Silhouette 0,325 (+97% sobre o baseline). Hit Rate@10 de recomendacao: 0,024 em 1.000 clientes avaliados.

---

## Estrutura do Repositorio

```
├── data/
│   ├── download_dataset.py        # Script de aquisicao (Kaggle CLI)
│   ├── raw/                       # CSVs originais (nao versionados)
│   └── processed/                 # Features e segmentos gerados
├── notebooks/
│   └── 01_eda_exploratorio.ipynb  # EDA interativo
├── src/
│   ├── main.py                    # Orquestrador do pipeline
│   ├── config.py                  # Caminhos e constantes
│   ├── api/app.py                 # API FastAPI
│   ├── data/                      # EDA e ingestao
│   ├── features/                  # Feature engineering RFM
│   └── models/                    # Clustering, recomendador, monitoramento
├── models/                        # Artefatos serializados (*.joblib, *.npy)
├── reports/
│   ├── artigo.md / artigo.pdf
│   ├── slides.md / slides.pdf
│   ├── figures/                   # Graficos gerados pelo pipeline
│   ├── phases/                    # Relatorios por etapa CRISP-DM
│   ├── metrics/                   # JSONs de metricas por etapa
│   ├── data/                      # CSVs de diagnostico e experimentos
│   └── mlflow.db                  # Banco SQLite do MLflow (nao versionado)
├── tests/                         # Suite de testes (22 casos)
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## Como rodar

### Com Makefile (recomendado)

```bash
# 1. Instalar dependencias
make install

# 2. Baixar o dataset Olist (requer kaggle CLI configurado)
make download

# 3. Executar pipeline completo (EDA → features → modelo → recomendador)
make run

# 4. Subir a API
make api

# 5. Executar testes
make test

# 6. Ver experimentos no MLflow
make mlflow-ui
```

### Manualmente (Linux/Mac)

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python -m src.main
uvicorn src.api.app:app --reload
```

### Manualmente (Windows PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m src.main
.venv\Scripts\python -m uvicorn src.api.app:app --reload
```

### Via Docker

```bash
# Build da imagem (requer make run antes para gerar models/ e data/processed/)
make docker-build

# Sobe o container com volumes montados (necessario para treinamento e serving)
make docker-run
```

> O `make docker-run` monta `data/raw/`, `data/processed/` e `models/` como volumes.
> Isso permite que o endpoint `POST /train` re-treine o modelo de dentro do container
> e que os novos artefatos sejam persistidos no host.

---

## API

Apos subir a API em `http://localhost:8000`. Documentacao interativa disponivel em `/docs`.

### Infra

| Endpoint | Metodo | Descricao |
|---|---|---|
| `/health` | GET | Status da API |

### Segmentacao

| Endpoint | Metodo | Descricao |
|---|---|---|
| `/segments` | GET | Lista todos os segmentos com cluster_id, rotulo e contagem de clientes |
| `/segment/{customer_unique_id}` | GET | Retorna cluster_id e rotulo de um cliente |

### Recomendacao

| Endpoint | Metodo | Descricao |
|---|---|---|
| `/recommend/{customer_unique_id}` | GET | Top-N produtos por similaridade de perfil (individual) |
| `/recommend/segment/{cluster_id}` | GET | Top-N produtos mais populares do segmento (em lote) |

### Treinamento

| Endpoint | Metodo | Descricao |
|---|---|---|
| `/train` | POST | Dispara o pipeline completo em background (~4min30s) |
| `/train/status/{job_id}` | GET | Acompanha o progresso e retorna metricas ao final |
| `/train` | GET | Lista todos os jobs de treinamento da sessao |

---

## Resultados principais

| Metrica | Baseline | Melhorado |
|---------|----------|-----------|
| Algoritmo | K-Means | K-Means |
| Features | 30 (RFM + categoria + pagamento) | 5 (RFM-core com log1p) |
| Melhor k | 8 | 5 |
| Silhouette Score | 0,165 | **0,325** (+97%) |
| Davies-Bouldin | 1,555 | — |
| Experimentos MLflow | 6 | 16 |

| Metrica | Valor |
|---------|-------|
| Clientes unicos | 96.096 |
| Clientes com 1 pedido apenas | 96,88% |
| Clientes modelados | 93.358 |
| Segmentos finais | 5 |
| Precision@10 (recomendacao) | 0,0024 |
| Hit Rate@10 (recomendacao) | 0,024 |

---

## Relatorios CRISP-DM

Os relatorios em `reports/phases/` cobrem cada etapa da metodologia:

| Arquivo | Etapa |
|---|---|
| `01_business_understanding.md` | Problema e criterios de sucesso |
| `02_eda_data_understanding.md` | Distribuicoes e qualidade dos dados |
| `03_data_preparation.md` | Joins e limpeza |
| `04_feature_engineering.md` | RFM e features de categoria |
| `05_modeling_clustering.md` | K-Means, experimentos, segmentos |
| `06_recommendation.md` | KNN, validacao offline |
| `07_api_deployment_monitoring.md` | FastAPI e drift mensal |
| `08_outliers_dimensionality.md` | Estudo diagnostico (PCA, log-transform) |

---

*Projeto AV2 — Ciencia de Dados Aplicada*
