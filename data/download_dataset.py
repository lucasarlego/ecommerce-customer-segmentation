"""Script de aquisicao do dataset Olist do Kaggle.

Uso:
    python data/download_dataset.py

Pre-requisitos:
    pip install kaggle
    Configurar credenciais em ~/.kaggle/kaggle.json
    (obtenha em https://www.kaggle.com/settings > API > Create New Token)
"""

import subprocess
import sys
import zipfile
from pathlib import Path

RAW_DIR = Path(__file__).parent / "raw"
DATASET_SLUG = "olistbr/brazilian-ecommerce"

EXPECTED_FILES = [
    "olist_customers_dataset.csv",
    "olist_orders_dataset.csv",
    "olist_order_items_dataset.csv",
    "olist_order_payments_dataset.csv",
    "olist_order_reviews_dataset.csv",
    "olist_products_dataset.csv",
    "product_category_name_translation.csv",
    "olist_sellers_dataset.csv",
    "olist_geolocation_dataset.csv",
]


def download() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    missing = [f for f in EXPECTED_FILES if not (RAW_DIR / f).exists()]
    if not missing:
        print("Todos os arquivos ja existem em data/raw/. Nada a fazer.")
        return

    print(f"Baixando dataset '{DATASET_SLUG}' para {RAW_DIR}...")
    result = subprocess.run(
        [
            sys.executable, "-m", "kaggle", "datasets", "download",
            "-d", DATASET_SLUG,
            "-p", str(RAW_DIR),
            "--unzip",
        ],
        check=False,
    )

    if result.returncode != 0:
        print(
            "\nFalha ao baixar via kaggle CLI.\n"
            "Alternativa manual:\n"
            f"  1. Acesse https://www.kaggle.com/datasets/{DATASET_SLUG}\n"
            "  2. Clique em 'Download' e extraia os CSVs em data/raw/\n"
        )
        sys.exit(1)

    still_missing = [f for f in EXPECTED_FILES if not (RAW_DIR / f).exists()]
    if still_missing:
        print(f"Aviso: arquivos nao encontrados apos download: {still_missing}")
    else:
        print("Download completo. Todos os CSVs estao em data/raw/")


if __name__ == "__main__":
    download()
