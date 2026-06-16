# Ecommerce Customer Segmentation

Projeto academico de Ciencia de Dados Aplicada (AV2) usando CRISP-DM completo sobre o dataset publico Brazilian E-Commerce Public Dataset by Olist.

**Objetivo:** segmentar 96.096 clientes com RFM + clustering nao supervisionado e recomendar produtos por similaridade dentro de cada segmento, expondo os resultados via API REST.

**Resultado principal:** K-Means com `k=8`, Silhouette `0,165`, Davies-Bouldin `1,555`. Hit Rate@10 de recomendacao: `0,065` em 1.000 clientes avaliados.

---

## Estrutura do Repositorio

```
├── data/
│   ├── download_dataset.py   # Script de aquisicao (Kaggle CLI)
│   ├── raw/                  # CSVs originais (nao versionados)
│   └── processed/            # Features e segmentos gerados
├── notebooks/
│   └── 01_eda_exploratorio.ipynb   # EDA interativo
├── src/
│   ├── main.py               # Orquestrador do pipeline
│   ├── config.py             # Caminhos e constantes
│   ├── api/app.py            # API FastAPI
│   ├── data/                 # EDA e ingestao
│   ├── features/             # Feature engineering RFM
│   └── models/               # Clustering, recomendador, monitoramento
├── models/                   # Artefatos serializados (*.joblib)
├── reports/
│   ├── artigo.md / artigo.pdf
│   ├── slides.md / slides.pdf
│   ├── figures/              # Graficos gerados pelo pipeline
│   └── mlruns/               # Experimentos MLflow
├── tests/                    # Suite de testes
├── Dockerfile
├── Makefile
└── pyproject.toml
```

---

## Como rodar

### Com Makefile (recomendado)

> **Pre-requisito da API:** os endpoints `/segment` e `/recommend` dependem dos dados
> processados gerados por `make run`. Execute os passos 2 e 3 antes de subir a API.

```bash
# 1. Instalar dependencias
make install

# 2. Baixar o dataset Olist (requer kaggle CLI configurado)
python data/download_dataset.py

# 3. Executar pipeline completo (EDA → features → modelo → recomendador)
#    Gera os arquivos em data/processed/ que a API precisa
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
docker build -t olist-segmentation .
docker run --rm -p 8000:8000 olist-segmentation
```

---

## API

Apos subir a API em `http://localhost:8000`:

| Endpoint | Descricao |
|----------|-----------|
| `GET /health` | Status da API |
| `GET /segment/{customer_unique_id}` | Retorna cluster e rotulo do segmento |
| `GET /recommend/{customer_unique_id}?top_n=10` | Lista top-N produtos recomendados |

---

## Resultados principais

| Metrica | Valor |
|---------|-------|
| Clientes unicos | 96.096 |
| Clientes com 1 pedido apenas | 96,88% |
| Clientes modelados | 93.358 |
| Melhor k (K-Means) | 8 |
| Silhouette Score | 0,165 |
| Davies-Bouldin Index | 1,555 |
| Precision@10 (recomendacao) | 0,0068 |
| Hit Rate@10 (recomendacao) | 0,065 |
| Experimentos MLflow | 6 (k=3..8) |

---

## Relatorios

Os relatorios numerados em `reports/` cobrem cada etapa do CRISP-DM:

- `01_business_understanding.md` — Problema e criterios de sucesso
- `02_eda_data_understanding.md` — Distribuicoes e qualidade dos dados
- `03_data_preparation.md` — Joins e limpeza
- `04_feature_engineering.md` — RFM e features de categoria
- `05_modeling_clustering.md` — K-Means, experimentos, segmentos
- `06_recommendation.md` — KNN, validacao offline
- `07_api_deployment_monitoring.md` — FastAPI e drift mensal
- `08_outliers_dimensionality.md` — Estudo diagnostico (PCA, log-transform)

---

## Nota tecnica sobre qualidade do clustering

A separacao dos clusters e moderada (Silhouette 0,165) — reflexo direto de 96,88% dos clientes terem apenas um pedido. Um estudo diagnostico em `reports/08_outliers_dimensionality.md` testou PCA, log-transform e remocao de outliers; a baseline com k=8 foi mantida como melhor configuracao equilibrada.

---

*Projeto AV2 — Ciencia de Dados Aplicada*
