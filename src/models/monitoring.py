from __future__ import annotations

import json

import pandas as pd

from src.config import DATA_PROCESSED, REPORTS_DATA_DIR, REPORTS_METRICS_DIR, REPORTS_PHASES_DIR, ensure_project_dirs


def build_drift_report() -> dict[str, object]:
    ensure_project_dirs()
    analytical = pd.read_csv(DATA_PROCESSED / "olist_analytical_dataset.csv")
    analytical = analytical[analytical["is_delivered"].astype(str).str.lower().isin(["true", "1"])].copy()
    analytical["order_purchase_timestamp"] = pd.to_datetime(analytical["order_purchase_timestamp"])
    analytical["order_month"] = analytical["order_purchase_timestamp"].dt.to_period("M").astype(str)

    reference_date = analytical["order_purchase_timestamp"].max() + pd.Timedelta(days=1)
    monthly_customer = analytical.groupby(["order_month", "customer_unique_id"]).agg(
        recency=("order_purchase_timestamp", lambda s: (reference_date - s.max()).days),
        monetary=("gross_item_value", "sum"),
        frequency=("order_id", "nunique"),
    )
    monthly_summary = monthly_customer.groupby("order_month").agg(
        customers=("recency", "count"),
        recency_mean=("recency", "mean"),
        recency_median=("recency", "median"),
        monetary_mean=("monetary", "mean"),
        monetary_median=("monetary", "median"),
        frequency_mean=("frequency", "mean"),
    )
    baseline = monthly_summary.iloc[: min(3, len(monthly_summary))][
        ["recency_mean", "monetary_mean"]
    ].mean()
    monthly_summary["recency_mean_delta_vs_baseline"] = monthly_summary["recency_mean"] - baseline["recency_mean"]
    monthly_summary["monetary_mean_delta_vs_baseline"] = monthly_summary["monetary_mean"] - baseline["monetary_mean"]

    monthly_summary.to_csv(REPORTS_DATA_DIR / "monitoring_monthly_feature_drift.csv")
    metrics = {
        "months": int(len(monthly_summary)),
        "baseline_months": int(min(3, len(monthly_summary))),
        "max_abs_recency_delta": float(monthly_summary["recency_mean_delta_vs_baseline"].abs().max()),
        "max_abs_monetary_delta": float(monthly_summary["monetary_mean_delta_vs_baseline"].abs().max()),
    }
    (REPORTS_METRICS_DIR / "monitoring_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    write_monitoring_report(metrics, monthly_summary)
    return metrics


def write_monitoring_report(metrics: dict[str, object], monthly_summary: pd.DataFrame) -> None:
    report = f"""# 07 - API, Deployment e Monitoramento

## Objetivo
Disponibilizar endpoints FastAPI para segmento e recomendacao, e criar monitoramento simples de drift de features entre meses.

## Codigo executado
- `python -m src.models.monitoring`
- Validacao de import da API com `python -m pytest`

## API
- `GET /segment/{{customer_unique_id}}`: retorna `cluster_id` e label de negocio.
- `GET /recommend/{{customer_unique_id}}`: retorna produtos recomendados com categoria e score.
- `GET /health`: endpoint tecnico de saude.

## Monitoramento
O script compara distribuicoes mensais de `recency`, `monetary` e `frequency`. A linha de base usa os primeiros meses disponiveis e calcula deltas de medias mensais.

## Resultados observados
- Meses analisados: {metrics["months"]}.
- Meses na baseline: {metrics["baseline_months"]}.
- Maior delta absoluto de recency media: {metrics["max_abs_recency_delta"]:.4f}.
- Maior delta absoluto de monetary medio: {metrics["max_abs_monetary_delta"]:.4f}.

## Amostra do resumo mensal
```text
{monthly_summary.tail(8).to_string()}
```

## Arquivos gerados
- `src/api/app.py`
- `reports/monitoring_monthly_feature_drift.csv`
- `reports/monitoring_metrics.json`
"""
    (REPORTS_PHASES_DIR / "07_api_deployment_monitoring.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    result = build_drift_report()
    print(json.dumps(result, indent=2))
