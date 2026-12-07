"""Exemplo mínimo do guia (docs/guia_8_passos.md): previsão mensal com IA e quantidade a pedir pela margem
calibrada no passado.  Entrada: CSV com as colunas item, data (primeiro dia do mês) e vendas.

Uso:  pip install statsforecast chronos-forecasting torch pandas
      python previsao_e_pedido.py vendas.csv 0.9      # 0.9 = nível de serviço
Saída: previsao_e_pedido.csv com q10, q50, q90, incerteza (q90 − q10) e pedido de cada item nos próximos 12 meses.
"""
import sys
import numpy as np, pandas as pd, torch
from statsforecast import StatsForecast
from statsforecast.models import AutoETS, AutoTheta, AutoARIMA
from chronos import Chronos2Pipeline

H = 12
PIPE = Chronos2Pipeline.from_pretrained('amazon/chronos-2', device_map='cpu')

def prever(df):
    # mediana de ETS, Theta, ARIMA e Chronos-2 em conjunto: q10, q50 e q90 de cada item, 1 a 12 meses à frente
    d = df.rename(columns={'item': 'unique_id', 'data': 'ds', 'vendas': 'y'})
    est = StatsForecast([AutoETS(season_length=12), AutoTheta(season_length=12), AutoARIMA(season_length=12)],
                        freq='MS', n_jobs=-1).forecast(df=d, h=H, level=[80])
    prev = [pd.DataFrame({'item': est.unique_id.values, 'data': est.ds.values, 'q10': est[f'{m}-lo-80'].values,
                          'q50': est[m].values, 'q90': est[f'{m}-hi-80'].values})
            for m in ('AutoETS', 'AutoTheta', 'AutoARIMA')]
    itens = sorted(d.unique_id.unique())
    ctx = [torch.tensor(d[d.unique_id == i].sort_values('ds').y.values, dtype=torch.float32) for i in itens]
    q, _ = PIPE.predict_quantiles(ctx, prediction_length=H, quantile_levels=[0.1, 0.5, 0.9], cross_learning=True, batch_size=256)
    for i, Q in zip(itens, q):
        Q = np.asarray(Q).reshape(-1, H, 3)[0]
        ult = d[d.unique_id == i].ds.max()
        prev.append(pd.DataFrame({'item': i, 'data': pd.date_range(ult + pd.DateOffset(months=1), periods=H, freq='MS'),
                                  'q10': Q[:, 0], 'q50': Q[:, 1], 'q90': Q[:, 2]}))
    p = pd.concat(prev).groupby(['item', 'data'])[['q10', 'q50', 'q90']].median().reset_index()
    p['incerteza'] = (p.q90 - p.q10).clip(lower=0.01)   # largura da faixa, em unidades
    return p

def calibra(df, servico, origens=12):
    # refaz a previsão em datas passadas e mede o erro em unidades de incerteza
    datas = sorted(df.data.unique())[-origens - H:-H]
    erros = []
    for o in datas:
        p = prever(df[df.data <= o]).merge(df, on=['item', 'data'])
        erros.append(((p.vendas - p.q50) / p.incerteza).values)
    return np.quantile(np.concatenate(erros), servico)

df = pd.read_csv(sys.argv[1], parse_dates=['data'])
servico = float(sys.argv[2])
k = calibra(df, servico)
p = prever(df)
p['pedido'] = (p.q50 + k * p.incerteza).clip(lower=0)
p.to_csv('previsao_e_pedido.csv', index=False)
