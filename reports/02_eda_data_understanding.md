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

## Graficos e perguntas respondidas

### 1. Qual e a distribuicao dos status dos pedidos?
![Distribuicao dos status dos pedidos](figures/order_status.png)

Este grafico responde se a base e majoritariamente composta por compras concluidas ou se ha muitos pedidos cancelados, indisponiveis ou ainda em processamento. Como `delivered` domina a distribuicao, faz sentido usar pedidos entregues como base principal para as etapas de feature engineering, clustering e recomendacao.

### 2. Como os pedidos evoluem ao longo do tempo?
![Pedidos por mes](figures/orders_by_month.png)

Este grafico mostra a serie temporal de pedidos por mes. Ele ajuda a entender a cobertura historica do dataset, identificar crescimento da operacao e perceber meses incompletos nas extremidades da base. Essa informacao e importante para calcular `recency`, pois a referencia temporal precisa vir da ultima data real do dataset.

### 3. Quais estados concentram mais clientes?
![Clientes por estado](figures/customers_by_state.png)

Este grafico responde onde esta concentrada a base de clientes. SP aparece como o principal estado, o que indica forte concentracao geografica. A informacao foi mantida como contexto descritivo, mas nao entrou diretamente nas features principais para evitar ampliar o escopo alem de RFM, categorias, pagamento, review e frete/preco.

### 4. Quais categorias de produto sao mais frequentes?
![Top categorias](figures/top_categories.png)

Este grafico responde quais categorias aparecem mais nas compras. Ele justifica o uso das top 20 categorias no perfil de cliente: usar todas as categorias deixaria a matriz mais esparsa, enquanto as categorias mais frequentes capturam boa parte do comportamento de compra.

### 5. Como se distribuem os precos dos itens?
![Distribuicao de preco](figures/price_distribution.png)

Este grafico mostra a concentracao de compras em tickets mais baixos e a existencia de cauda longa com itens mais caros. Isso reforca a necessidade de normalizar as features antes do K-Means, porque `monetary` e valores de compra podem ter escala muito diferente das proporcoes de categoria.

### 6. Como se distribui o valor do frete?
![Distribuicao de frete](figures/freight_distribution.png)

Este grafico responde se o frete tem comportamento concentrado ou muito disperso. A distribuicao tambem tem cauda, por isso o frete foi usado de forma relativa em `avg_freight_ratio`, evitando que apenas o valor absoluto do frete domine a interpretacao.

### 7. Quais meios de pagamento sao mais usados?
![Tipos de pagamento](figures/payment_types.png)

Este grafico responde qual forma de pagamento e predominante. Cartao de credito e boleto concentram a maior parte dos registros, entao o pagamento preferido foi transformado em one-hot encoding para entrar como sinal comportamental do cliente.

### 8. Como os clientes avaliam os pedidos?
![Notas de avaliacao](figures/review_scores.png)

Este grafico mostra a distribuicao de `review_score`. A maior concentracao em nota 5 indica satisfacao alta em muitos pedidos, mas tambem existe volume relevante de nota 1. Por isso a media de review por cliente foi mantida como feature opcional util para diferenciar perfis de experiencia.

## Interpretacao
A EDA mostra que a base e adequada para segmentacao, mas tem uma restricao estrutural importante: 96.88% dos clientes possuem apenas um pedido. Isso muda a estrategia do projeto. Em vez de tentar recomendar produtos com collaborative filtering individual, que depende de historico recorrente por cliente, a solucao deve criar perfis de clientes e recomendar com base em clientes parecidos dentro do mesmo segmento.

Tambem ficou claro que a modelagem deve usar `customer_unique_id` como chave real de cliente, porque `customer_id` representa a relacao do cliente com um pedido especifico. Usar `customer_id` inflaria a quantidade de clientes e quebraria o calculo correto de frequencia.

Os status dos pedidos indicam que a base e majoritariamente composta por pedidos entregues, entao a etapa seguinte deve priorizar compras concluidas. Isso reduz ruido de pedidos cancelados, indisponiveis ou ainda nao finalizados. As distribuicoes de preco e frete mostram escalas diferentes e caudas longas, o que reforca a necessidade de normalizacao antes do K-Means.

As categorias de produto possuem concentracao em alguns grupos, como `bed_bath_table`, `health_beauty` e `sports_leisure`. Por isso, o perfil de categoria sera construido com as top 20 categorias, equilibrando informacao comportamental e controle de esparsidade. Pagamento e review tambem trazem sinais uteis: pagamento preferido entra como variavel categorica codificada, e review medio entra como indicador da experiencia do cliente.

Por fim, a geolocalizacao foi analisada, mas nao escolhida para a modelagem principal. Ela tem cerca de 1 milhao de linhas e muitas duplicidades por CEP, enquanto o escopo definido no projeto ja e atendido por RFM, categoria, pagamento, review e frete/preco. A decisao evita complexidade adicional sem perder o foco do problema.

Conclusao pratica: a proxima etapa deve gerar uma tabela com uma linha por `customer_unique_id`, usando pedidos entregues, RFM, proporcoes das top categorias, review medio, pagamento preferido e razao frete/preco. Essa tabela sera a entrada direta para clustering e recomendacao.

## Arquivos gerados
- `reports/eda_table_profile.csv`
- `reports/eda_missing_by_column.csv`
- `reports/eda_order_status.csv`
- `reports/eda_orders_by_month.csv`
- `reports/eda_top_categories.csv`
- `reports/eda_metrics.json`
- `reports/figures/*.png`
