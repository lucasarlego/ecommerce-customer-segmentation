.PHONY: install run api test docker-build docker-run lint help

PYTHON := python
VENV   := .venv

help:
	@echo "Comandos disponiveis:"
	@echo "  make install      Cria venv e instala dependencias"
	@echo "  make download     Baixa os CSVs do Kaggle para data/raw/"
	@echo "  make run          Executa o pipeline completo (EDA → features → modelo → API)"
	@echo "  make api          Sobe a API FastAPI em localhost:8000"
	@echo "  make test         Executa a suite de testes com pytest"
	@echo "  make docker-build Constroi a imagem Docker"
	@echo "  make docker-run   Executa o container na porta 8000"
	@echo "  make mlflow-ui    Abre a interface do MLflow"

install:
	$(PYTHON) -m venv $(VENV)
	$(VENV)/bin/pip install --upgrade pip
	$(VENV)/bin/pip install -e ".[dev]"
	@echo "Ambiente pronto. Ative com: source $(VENV)/bin/activate"

download:
	$(VENV)/bin/python data/download_dataset.py

run:
	$(VENV)/bin/python -m src.main

api:
	$(VENV)/bin/uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

test:
	$(VENV)/bin/pytest -q

docker-build:
	docker build -t olist-segmentation:latest .

docker-run:
	docker run --rm -p 8000:8000 \
		-v $(PWD)/data/raw:/app/data/raw \
		-v $(PWD)/data/processed:/app/data/processed \
		-v $(PWD)/models:/app/models \
		olist-segmentation:latest

mlflow-ui:
	$(VENV)/bin/mlflow ui --backend-store-uri sqlite:///reports/mlflow.db --port 5000
