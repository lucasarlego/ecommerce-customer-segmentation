from __future__ import annotations

import json

import pandas as pd

from src.config import (
    DATA_PROCESSED,
    REFERENCE_DATE_BUFFER_DAYS,
    REPORTS_DATA_DIR,
    REPORTS_METRICS_DIR,
    REPORTS_PHASES_DIR,
    TOP_N_CATEGORIES,
    ensure_project_dirs,
)


def build_customer_features(df: pd.DataFrame, top_n_categories: int = TOP_N_CATEGORIES) -> tuple[pd.DataFrame, list[str]]:
    delivered = df[df["is_delivered"]].copy()
    delivered["order_purchase_timestamp"] = pd.to_datetime(delivered["order_purchase_timestamp"])
    reference_date = delivered["order_purchase_timestamp"].max() + pd.Timedelta(days=REFERENCE_DATE_BUFFER_DAYS)

    orders = delivered.groupby("customer_unique_id").agg(
        recency=("order_purchase_timestamp", lambda s: (reference_date - s.max()).days),
        frequency=("order_id", "nunique"),
        monetary=("gross_item_value", "sum"),
        avg_review_score=("review_score", "mean"),
        avg_freight=("freight_value", "mean"),
        avg_price=("price", "mean"),
        customer_state=("customer_state", lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"),
        preferred_payment_type=("payment_type", lambda s: s.mode().iat[0] if not s.mode().empty else "unknown"),
    )
    orders["avg_review_score"] = orders["avg_review_score"].fillna(orders["avg_review_score"].median())
    orders["avg_freight_ratio"] = (orders["avg_freight"] / orders["avg_price"].replace(0, pd.NA)).fillna(0)

    top_categories = (
        delivered["product_category_name_english"].value_counts().head(top_n_categories).index.tolist()
    )
    category_counts = (
        delivered[delivered["product_category_name_english"].isin(top_categories)]
        .groupby(["customer_unique_id", "product_category_name_english"])
        .size()
        .unstack(fill_value=0)
    )
    total_items = delivered.groupby("customer_unique_id").size()
    category_props = category_counts.div(total_items, axis=0).fillna(0)
    category_props = category_props.add_prefix("cat_prop_")

    payment_dummies = pd.get_dummies(orders["preferred_payment_type"], prefix="pay", dtype=float)
    features = pd.concat(
        [
            orders[
                [
                    "recency",
                    "frequency",
                    "monetary",
                    "avg_review_score",
                    "avg_freight_ratio",
                    "customer_state",
                    "preferred_payment_type",
                ]
            ],
            category_props,
            payment_dummies,
        ],
        axis=1,
    ).fillna(0)
    features = features.reset_index()
    return features, top_categories


def write_feature_report(features: pd.DataFrame, top_categories: list[str]) -> None:
    numeric = features.select_dtypes(include="number")
    metrics = {
        "customers": int(len(features)),
        "numeric_features": int(numeric.shape[1]),
        "top_categories": top_categories,
        "recency_min": float(features["recency"].min()),
        "recency_max": float(features["recency"].max()),
        "frequency_mean": float(features["frequency"].mean()),
        "monetary_median": float(features["monetary"].median()),
    }
    numeric.describe().T.to_csv(REPORTS_DATA_DIR / "feature_summary.csv")
    (REPORTS_METRICS_DIR / "feature_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    report = f"""# 04 - Feature Engineering

## Objetivo
Criar uma linha por `customer_unique_id` com RFM, perfil de categoria, avaliacao media, pagamento preferido e razao media frete/preco.

## Codigo executado
`python -m src.features.build_features`

## Features construidas
- `recency`: dias desde o ultimo pedido ate a data maxima do dataset + 1 dia.
- `frequency`: quantidade de pedidos distintos.
- `monetary`: soma de `price + freight_value`.
- Proporcao de itens nas top {len(top_categories)} categorias.
- `avg_review_score`, `avg_freight_ratio` e one-hot de pagamento preferido.

## Resultados observados
- Clientes com features: {metrics["customers"]}.
- Features numericas para modelagem: {metrics["numeric_features"]}.
- Recency minima/maxima: {metrics["recency_min"]} / {metrics["recency_max"]}.
- Frequencia media: {metrics["frequency_mean"]:.4f}.
- Monetary mediano: R$ {metrics["monetary_median"]:.2f}.
- Top categorias usadas: {", ".join(top_categories)}.

## Arquivos gerados
- `data/processed/customer_features.csv`
- `reports/feature_summary.csv`
- `reports/feature_metrics.json`
"""
    (REPORTS_PHASES_DIR / "04_feature_engineering.md").write_text(report, encoding="utf-8")


def main() -> None:
    ensure_project_dirs()
    dataset = pd.read_csv(DATA_PROCESSED / "olist_analytical_dataset.csv")
    features, top_categories = build_customer_features(dataset)
    features.to_csv(DATA_PROCESSED / "customer_features.csv", index=False)
    write_feature_report(features, top_categories)
    print(json.dumps({"customers": len(features), "columns": features.shape[1]}, indent=2))


if __name__ == "__main__":
    main()
