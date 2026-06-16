# 07 - API, Deployment e Monitoramento

## Objetivo
Disponibilizar endpoints FastAPI para segmento e recomendacao, e criar monitoramento simples de drift de features entre meses.

## Codigo executado
- `python -m src.models.monitoring`
- Validacao de import da API com `python -m pytest`

## API
- `GET /segment/{customer_unique_id}`: retorna `cluster_id` e label de negocio.
- `GET /recommend/{customer_unique_id}`: retorna produtos recomendados com categoria e score.
- `GET /health`: endpoint tecnico de saude.

## Monitoramento
O script compara distribuicoes mensais de `recency`, `monetary` e `frequency`. A linha de base usa os primeiros meses disponiveis e calcula deltas de medias mensais.

## Resultados observados
- Meses analisados: 23.
- Meses na baseline: 3.
- Maior delta absoluto de recency media: 655.8205.
- Maior delta absoluto de monetary medio: 93.8884.

## Amostra do resumo mensal
```text
             customers  recency_mean  recency_median  monetary_mean  monetary_median  frequency_mean  recency_mean_delta_vs_baseline  monetary_mean_delta_vs_baseline
order_month                                                                                                                                                          
2018-01           6974    225.231718           225.0     154.557995          105.380        1.013622                     -448.088893                        41.049573
2018-02           6400    195.394062           195.0     150.963814          105.470        1.024219                     -477.926548                        37.455392
2018-03           6914    166.918571           167.0     162.076691          108.255        1.012872                     -506.402040                        48.568268
2018-04           6744    135.944247           135.0     167.983234          109.895        1.008007                     -537.376364                        54.474812
2018-05           6693    107.844464           108.0     168.650010          109.000        1.008367                     -565.476146                        55.141588
2018-06           6061     74.975747            75.0     166.965565          112.670        1.006270                     -598.344864                        53.457143
2018-07           6100     42.977869            42.0     168.492997          110.580        1.009672                     -630.342742                        54.984574
2018-08           6310     17.500158            18.0     156.179341          101.750        1.006498                     -655.820452                        42.670918
```

## Arquivos gerados
- `src/api/app.py`
- `reports/monitoring_monthly_feature_drift.csv`
- `reports/monitoring_metrics.json`
