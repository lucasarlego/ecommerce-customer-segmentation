# 02 - EDA e Data Understanding

## Objetivo
Entender os dados brutos do Olist antes de qualquer modelagem, validando tabelas, chaves, datas, valores, categorias, pagamentos e avaliacoes.

## Codigo executado
`python -m src.data.eda`

## Resultados observados
- Periodo dos pedidos: 2016-09-04 21:15:19 ate 2018-10-17 17:30:18.
- Pedidos distintos: 99441.
- Clientes unicos por `customer_unique_id`: 96096.
- Participacao de clientes com apenas 1 pedido: 96.88%.
- Participacao de pedidos entregues: 97.02%.
- Valor mediano por pedido, considerando preco + frete: R$ 105.29.
- Estado com mais clientes: SP.
- Categoria mais frequente: bed_bath_table.

## Perfil das tabelas
```text
               table    rows  columns  duplicate_rows  missing_cells  missing_pct
           customers   99441        5               0              0       0.0000
              orders   99441        8               0           4908       0.6169
         order_items  112650        7               0              0       0.0000
            payments  103886        5               0              0       0.0000
             reviews   99224        7               0         145903      21.0063
            products   32951        9               0           2448       0.8255
category_translation      71        2               0              0       0.0000
             sellers    3095        4               0              0       0.0000
         geolocation 1000163        5          261831              0       0.0000
```

## Principais nulos
```text
   table                        column  missing  missing_pct
  orders order_delivered_customer_date     2965       2.9817
  orders  order_delivered_carrier_date     1783       1.7930
  orders             order_approved_at      160       0.1609
products         product_category_name      610       1.8512
products           product_name_lenght      610       1.8512
products    product_description_lenght      610       1.8512
products            product_photos_qty      610       1.8512
products              product_weight_g        2       0.0061
products             product_length_cm        2       0.0061
products             product_height_cm        2       0.0061
products              product_width_cm        2       0.0061
 reviews          review_comment_title    87656      88.3415
```

## Distribuicoes analisadas
- Status de pedidos: {'delivered': 96478, 'shipped': 1107, 'canceled': 625, 'unavailable': 609, 'invoiced': 314, 'processing': 301, 'created': 5, 'approved': 2}.
- Tipos de pagamento: {'credit_card': 76795, 'boleto': 19784, 'voucher': 5775, 'debit_card': 1529, 'not_defined': 3}.
- Notas de review: {1: 11424, 2: 3151, 3: 8179, 4: 19142, 5: 57328}.
- Top categorias: {'bed_bath_table': 11115, 'health_beauty': 9670, 'sports_leisure': 8641, 'furniture_decor': 8334, 'computers_accessories': 7827, 'housewares': 6964, 'watches_gifts': 5991, 'telephony': 4545, 'garden_tools': 4347, 'auto': 4235}.

## Interpretacao
A base tem volume suficiente para segmentacao por RFM e perfil de categoria. A alta proporcao de clientes com apenas um pedido confirma a restricao descrita no contexto: recomendacao colaborativa individual nao e adequada como abordagem principal. Por isso, a proxima etapa usa similaridade entre clientes dentro do mesmo segmento.

## Arquivos gerados
- `reports/data/eda_table_profile.csv`
- `reports/data/eda_missing_by_column.csv`
- `reports/data/eda_order_status.csv`
- `reports/data/eda_orders_by_month.csv`
- `reports/data/eda_top_categories.csv`
- `reports/metrics/eda_metrics.json`
- `reports/figures/*.png`
