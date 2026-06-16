# 06 - Recommendation

## Objetivo
Recomendar produtos para clientes usando vizinhos mais similares por cosseno dentro do mesmo segmento.

## Codigo executado
`python -m src.models.recommender`

## Procedimento
- O KNN usa a matriz normalizada salva pelo clustering.
- Para cliente existente, o sistema busca vizinhos no mesmo `cluster_id`.
- Produtos ja comprados pelo cliente sao filtrados.
- O score soma a similaridade dos vizinhos que compraram o produto.
- Para cliente fora da base, o fallback retorna produtos globalmente populares.

## Validacao offline
- Estrategia: clientes com 2+ pedidos, escondendo o ultimo pedido.
- Clientes elegiveis: 2801.
- Clientes avaliados: 1000.
- Precision@10: 0.0068.
- Hit Rate@10: 0.065.

## Interpretacao
Como a maioria dos clientes tem apenas um pedido, as metricas offline sao naturalmente baixas e devem ser lidas como validacao tecnica do ranking, nao como prova forte de preferencia individual. A abordagem ainda respeita a restricao do dataset ao recomendar a partir de clientes parecidos no mesmo segmento.

## Arquivos gerados
- `models/knn.joblib`
- `data/processed/product_recommendation_index.csv`
- `reports/recommendation_metrics.json`
