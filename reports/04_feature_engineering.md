# 04 - Feature Engineering

## Objetivo
Criar uma linha por `customer_unique_id` com RFM, perfil de categoria, avaliacao media, pagamento preferido e razao media frete/preco.

## Codigo executado
`python -m src.features.build_features`

## Features construidas
- `recency`: dias desde o ultimo pedido ate a data maxima do dataset + 1 dia.
- `frequency`: quantidade de pedidos distintos.
- `monetary`: soma de `price + freight_value`.
- Proporcao de itens nas top 20 categorias.
- `avg_review_score`, `avg_freight_ratio` e one-hot de pagamento preferido.

## Resultados observados
- Clientes com features: 93358.
- Features numericas para modelagem: 30.
- Recency minima/maxima: 1.0 / 714.0.
- Frequencia media: 1.0334.
- Monetary mediano: R$ 107.78.
- Top categorias usadas: bed_bath_table, health_beauty, sports_leisure, furniture_decor, computers_accessories, housewares, watches_gifts, telephony, garden_tools, auto, toys, cool_stuff, perfumery, baby, electronics, stationery, fashion_bags_accessories, pet_shop, office_furniture, unknown.

## Arquivos gerados
- `data/processed/customer_features.csv`
- `reports/feature_summary.csv`
- `reports/feature_metrics.json`
