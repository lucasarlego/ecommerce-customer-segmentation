from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import DATA_RAW, FIGURES_DIR, REPORTS_DATA_DIR, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR, ensure_project_dirs


CSV_FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "payments": "olist_order_payments_dataset.csv",
    "reviews": "olist_order_reviews_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "sellers": "olist_sellers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
}


def load_raw_tables() -> dict[str, pd.DataFrame]:
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in CSV_FILES.items():
        path = DATA_RAW / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing raw file: {path}")
        tables[name] = pd.read_csv(path)
    return tables


def _table_profile(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        rows.append(
            {
                "table": name,
                "rows": len(df),
                "columns": df.shape[1],
                "duplicate_rows": int(df.duplicated().sum()),
                "missing_cells": int(df.isna().sum().sum()),
                "missing_pct": round(float(df.isna().sum().sum() / df.size * 100), 4),
            }
        )
    return pd.DataFrame(rows)


def _missing_by_column(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in tables.items():
        for column in df.columns:
            missing = int(df[column].isna().sum())
            if missing:
                rows.append(
                    {
                        "table": name,
                        "column": column,
                        "missing": missing,
                        "missing_pct": round(float(missing / len(df) * 100), 4),
                    }
                )
    return pd.DataFrame(rows).sort_values(["table", "missing"], ascending=[True, False])


def _save_bar(data: pd.Series, title: str, xlabel: str, ylabel: str, path: Path) -> None:
    plt.figure(figsize=(10, 5))
    ax = data.plot(kind="bar")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _save_hist(series: pd.Series, title: str, xlabel: str, path: Path, bins: int = 50) -> None:
    plt.figure(figsize=(10, 5))
    sns.histplot(series.dropna(), bins=bins)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def run_eda() -> dict[str, object]:
    ensure_project_dirs()
    tables = load_raw_tables()

    orders = tables["orders"].copy()
    customers = tables["customers"].copy()
    items = tables["order_items"].copy()
    payments = tables["payments"].copy()
    reviews = tables["reviews"].copy()
    products = tables["products"].copy()
    translations = tables["category_translation"].copy()

    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["order_month"] = orders["order_purchase_timestamp"].dt.to_period("M").astype(str)

    orders_customers = orders.merge(customers, on="customer_id", how="left")
    customer_order_counts = orders_customers.groupby("customer_unique_id")["order_id"].nunique()
    one_order_share = float((customer_order_counts == 1).mean())

    item_orders = (
        items.merge(orders_customers, on="order_id", how="left")
        .merge(products[["product_id", "product_category_name"]], on="product_id", how="left")
        .merge(translations, on="product_category_name", how="left")
    )
    item_orders["product_category_name_english"] = item_orders[
        "product_category_name_english"
    ].fillna(item_orders["product_category_name"]).fillna("unknown")
    item_orders["gross_item_value"] = item_orders["price"] + item_orders["freight_value"]

    profile = _table_profile(tables)
    missing = _missing_by_column(tables)
    profile.to_csv(REPORTS_DATA_DIR / "eda_table_profile.csv", index=False)
    missing.to_csv(REPORTS_DATA_DIR / "eda_missing_by_column.csv", index=False)

    status_counts = orders["order_status"].value_counts()
    state_counts = customers["customer_state"].value_counts().head(15)
    monthly_orders = orders.groupby("order_month")["order_id"].nunique()
    top_categories = item_orders["product_category_name_english"].value_counts().head(20)
    payment_counts = payments["payment_type"].value_counts()
    review_counts = reviews["review_score"].value_counts().sort_index()

    status_counts.to_csv(REPORTS_DATA_DIR / "eda_order_status.csv")
    monthly_orders.to_csv(REPORTS_DATA_DIR / "eda_orders_by_month.csv")
    top_categories.to_csv(REPORTS_DATA_DIR / "eda_top_categories.csv")

    _save_bar(status_counts, "Order status distribution", "Status", "Orders", FIGURES_DIR / "order_status.png")
    _save_bar(state_counts, "Top customer states", "State", "Customers", FIGURES_DIR / "customers_by_state.png")
    _save_bar(monthly_orders, "Orders by month", "Month", "Orders", FIGURES_DIR / "orders_by_month.png")
    _save_bar(top_categories, "Top 20 categories", "Category", "Items", FIGURES_DIR / "top_categories.png")
    _save_bar(payment_counts, "Payment type distribution", "Payment type", "Rows", FIGURES_DIR / "payment_types.png")
    _save_bar(review_counts, "Review score distribution", "Score", "Reviews", FIGURES_DIR / "review_scores.png")
    _save_hist(items["price"], "Item price distribution", "Price", FIGURES_DIR / "price_distribution.png")
    _save_hist(items["freight_value"], "Freight value distribution", "Freight", FIGURES_DIR / "freight_distribution.png")

    metrics = {
        "tables": profile.to_dict(orient="records"),
        "date_min": str(orders["order_purchase_timestamp"].min()),
        "date_max": str(orders["order_purchase_timestamp"].max()),
        "orders": int(orders["order_id"].nunique()),
        "customers_unique": int(customers["customer_unique_id"].nunique()),
        "customer_ids": int(customers["customer_id"].nunique()),
        "one_order_customer_share": round(one_order_share, 4),
        "delivered_share": round(float((orders["order_status"] == "delivered").mean()), 4),
        "median_order_value": round(float(item_orders.groupby("order_id")["gross_item_value"].sum().median()), 2),
        "top_category": str(top_categories.index[0]),
        "top_state": str(state_counts.index[0]),
    }

    (REPORTS_METRICS_DIR / "eda_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_eda_report(metrics, profile, missing, top_categories, status_counts, payment_counts, review_counts)
    return metrics


def write_eda_report(
    metrics: dict[str, object],
    profile: pd.DataFrame,
    missing: pd.DataFrame,
    top_categories: pd.Series,
    status_counts: pd.Series,
    payment_counts: pd.Series,
    review_counts: pd.Series,
) -> None:
    profile_text = profile.to_string(index=False)
    missing_head = missing.head(12).to_string(index=False) if not missing.empty else "No missing values."
    report = f"""# 02 - EDA e Data Understanding

## Objetivo
Entender os dados brutos do Olist antes de qualquer modelagem, validando tabelas, chaves, datas, valores, categorias, pagamentos e avaliacoes.

## Codigo executado
`python -m src.data.eda`

## Resultados observados
- Periodo dos pedidos: {metrics["date_min"]} ate {metrics["date_max"]}.
- Pedidos distintos: {metrics["orders"]}.
- Clientes unicos por `customer_unique_id`: {metrics["customers_unique"]}.
- Participacao de clientes com apenas 1 pedido: {metrics["one_order_customer_share"]:.2%}.
- Participacao de pedidos entregues: {metrics["delivered_share"]:.2%}.
- Valor mediano por pedido, considerando preco + frete: R$ {metrics["median_order_value"]}.
- Estado com mais clientes: {metrics["top_state"]}.
- Categoria mais frequente: {metrics["top_category"]}.

## Perfil das tabelas
```text
{profile_text}
```

## Principais nulos
```text
{missing_head}
```

## Distribuicoes analisadas
- Status de pedidos: {status_counts.to_dict()}.
- Tipos de pagamento: {payment_counts.to_dict()}.
- Notas de review: {review_counts.to_dict()}.
- Top categorias: {top_categories.head(10).to_dict()}.

## Interpretacao
A base tem volume suficiente para segmentacao por RFM e perfil de categoria. A alta proporcao de clientes com apenas um pedido confirma a restricao descrita no contexto: recomendacao colaborativa individual nao e adequada como abordagem principal. Por isso, a proxima etapa usa similaridade entre clientes dentro do mesmo segmento.

## Arquivos gerados
- `reports/eda_table_profile.csv`
- `reports/eda_missing_by_column.csv`
- `reports/eda_order_status.csv`
- `reports/eda_orders_by_month.csv`
- `reports/eda_top_categories.csv`
- `reports/eda_metrics.json`
- `reports/figures/*.png`
"""
    (REPORTS_PHASES_DIR / "02_eda_data_understanding.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    result = run_eda()
    print(json.dumps(result, indent=2))
