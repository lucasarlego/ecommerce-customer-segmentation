# 01 - Business Understanding

## Objetivo
Segmentar clientes do e-commerce Olist e recomendar produtos com base em similaridade entre clientes do mesmo segmento.

## Contexto de negocio
O dataset contem compras reais de e-commerce brasileiro entre 2016 e 2018. Como o cliente pode aparecer com `customer_id` diferente em pedidos distintos, o projeto usa `customer_unique_id` como identificador de cliente.

## Problema
A maioria dos clientes tem somente um pedido. Isso enfraquece recomendacao colaborativa individual baseada em historico longo. A solucao escolhida e:

1. Criar perfil RFM e perfil de categorias por cliente.
2. Segmentar clientes com K-Means.
3. Recomendar produtos comprados por clientes similares dentro do mesmo segmento.

## Criterios de sucesso
- Gerar features com uma linha por `customer_unique_id`.
- Testar K-Means de `k=3` a `k=8`.
- Registrar metricas de clustering com Silhouette e Davies-Bouldin.
- Salvar scaler e modelo treinado.
- Implementar recomendacao top-N com filtro de produtos ja comprados.
- Validar recomendacao offline com Precision@K e Hit Rate.
- Expor API FastAPI para segmento e recomendacao.
- Gerar monitoramento simples de drift mensal.

## Fora do escopo
Nao foram usados dados externos, modelos supervisionados ou recomendacao colaborativa individual tradicional, pois isso contrariaria a restricao observada no dataset.
