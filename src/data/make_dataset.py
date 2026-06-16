from __future__ import annotations

import json

import pandas as pd

from src.config import DATA_PROCESSED, DATA_RAW, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR, ensure_project_dirs


def read_raw(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_RAW / name)


def build_analytical_dataset() -> pd.DataFrame:
    customers = read_raw("olist_customers_dataset.csv")
    orders = read_raw("olist_orders_dataset.csv")
    items = read_raw("olist_order_items_dataset.csv")
    products = read_raw("olist_products_dataset.csv")
    translations = read_raw("product_category_name_translation.csv")
    reviews = read_raw("olist_order_reviews_dataset.csv")
    payments = read_raw("olist_order_payments_dataset.csv")

    orders["order_purchase_timestamp"] = pd.to_datetime(orders["order_purchase_timestamp"])
    orders["order_approved_at"] = pd.to_datetime(orders["order_approved_at"])
    orders["order_delivered_customer_date"] = pd.to_datetime(orders["order_delivered_customer_date"])

    reviews_agg = reviews.groupby("order_id", as_index=False)["review_score"].mean()
    payment_mode = (
        payments.groupby(["order_id", "payment_type"]).size().reset_index(name="n")
        .sort_values(["order_id", "n", "payment_type"], ascending=[True, False, True])
        .drop_duplicates("order_id")[["order_id", "payment_type"]]
    )
    payment_value = payments.groupby("order_id", as_index=False)["payment_value"].sum()

    dataset = (
        orders.merge(customers, on="customer_id", how="left")
        .merge(items, on="order_id", how="inner")
        .merge(products, on="product_id", how="left")
        .merge(translations, on="product_category_name", how="left")
        .merge(reviews_agg, on="order_id", how="left")
        .merge(payment_mode, on="order_id", how="left")
        .merge(payment_value, on="order_id", how="left")
    )
    dataset["product_category_name_english"] = dataset["product_category_name_english"].fillna(
        dataset["product_category_name"]
    ).fillna("unknown")
    dataset["gross_item_value"] = dataset["price"] + dataset["freight_value"]
    dataset["is_delivered"] = dataset["order_status"].eq("delivered")
    return dataset


def write_preparation_report(df: pd.DataFrame) -> None:
    delivered = df[df["is_delivered"]]
    metrics = {
        "rows_item_level": int(len(df)),
        "delivered_rows_item_level": int(len(delivered)),
        "orders_with_items": int(df["order_id"].nunique()),
        "delivered_orders_with_items": int(delivered["order_id"].nunique()),
        "unique_customers": int(df["customer_unique_id"].nunique()),
        "delivered_unique_customers": int(delivered["customer_unique_id"].nunique()),
        "categories": int(df["product_category_name_english"].nunique()),
        "missing_customer_unique_id": int(df["customer_unique_id"].isna().sum()),
    }
    (REPORTS_METRICS_DIR / "data_preparation_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    report = f"""# 03 - Data Preparation

## Objetivo
Construir a base analitica relacional em nivel de item de pedido, preservando `customer_unique_id` como identificador de cliente.

## Codigo executado
`python -m src.data.make_dataset`

## Decisoes de preparacao
- Joins principais: customers -> orders -> order_items -> products.
- Categorias foram traduzidas para ingles com `product_category_name_translation.csv`.
- Reviews foram agregadas por media em nivel de pedido.
- Pagamento preferido foi preparado a partir do tipo mais frequente por pedido.
- Para modelagem, a etapa seguinte usa pedidos entregues, pois representam compras concluidas.
- `olist_geolocation_dataset.csv` foi analisado na EDA, mas nao entra no modelo principal por custo e por nao ser necessario para RFM + categorias.

## Resultados observados
- Linhas item-pedido: {metrics["rows_item_level"]}.
- Linhas entregues item-pedido: {metrics["delivered_rows_item_level"]}.
- Pedidos com itens: {metrics["orders_with_items"]}.
- Pedidos entregues com itens: {metrics["delivered_orders_with_items"]}.
- Clientes unicos na base com itens: {metrics["unique_customers"]}.
- Clientes unicos entregues: {metrics["delivered_unique_customers"]}.
- Categorias traduzidas/distintas: {metrics["categories"]}.
- Nulos em `customer_unique_id`: {metrics["missing_customer_unique_id"]}.

## Arquivos gerados
- `data/processed/olist_analytical_dataset.csv`
- `reports/data_preparation_metrics.json`
"""
    (REPORTS_PHASES_DIR / "03_data_preparation.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_project_dirs()
    dataset = build_analytical_dataset()
    dataset.to_csv(DATA_PROCESSED / "olist_analytical_dataset.csv", index=False)
    write_preparation_report(dataset)
    print(json.dumps({"rows": len(dataset), "columns": dataset.shape[1]}, indent=2))


if __name__ == "__main__":
    main()
