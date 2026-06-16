# 03 - Data Preparation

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
- Linhas item-pedido: 112650.
- Linhas entregues item-pedido: 110197.
- Pedidos com itens: 98666.
- Pedidos entregues com itens: 96478.
- Clientes unicos na base com itens: 95420.
- Clientes unicos entregues: 93358.
- Categorias traduzidas/distintas: 74.
- Nulos em `customer_unique_id`: 0.

## Arquivos gerados
- `data/processed/olist_analytical_dataset.csv`
- `reports/data_preparation_metrics.json`
