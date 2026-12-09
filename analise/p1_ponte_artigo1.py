"""Ponte com o primeiro artigo (Alves, 2026, Revista Tópicos, v. 4, n. 38) e conferência de contaminação.
(1) A série do primeiro artigo, Brasil | Tecidos, vestuário e calçados, no teste deste estudo: erro de cada modelo,
    e o ETS e o ARIMA também com a pandemia (mar/2020–dez/2021) imputada no histórico, como fez o primeiro artigo.
(2) Efeito da imputação da pandemia em todas as séries (ETS e ARIMA).
(3) Erro relativo ao ingênuo por ano-alvo: os alvos de 2026 vêm depois do lançamento de todos os modelos pré-treinados,
    que não podem tê-los visto no treino.
Saídas: p1_serie_artigo1.csv, p1_imputacao.csv, p1_por_ano_alvo.csv"""
import numpy as np
import pandas as pd
from base import OUT, painel, meta

p = painel(); M = meta(p)
d = pd.read_parquet(f"{OUT}/previsoes_teste.parquet")
real = p.set_index(["unique_id", "data"]).valor
esc = {u: (g.set_index("data").valor - g.set_index("data").valor.shift(12)).abs().expanding().mean() for u, g in p.groupby("unique_id")}
imp = pd.read_parquet("previsoes/estatisticos_imputado.parquet")
imp["origem"] = pd.to_datetime(imp.origem); imp["data_alvo"] = pd.to_datetime(imp.data_alvo)
imp["y"] = real.reindex(list(zip(imp.unique_id, imp.data_alvo))).values
imp["escala"] = [esc[u].get(o) for u, o in zip(imp.unique_id, imp.origem)]
imp["ape"] = 100 * (imp.q50 - imp.y).abs() / imp.y; imp["mase"] = (imp.q50 - imp.y).abs() / imp.escala
imp["modelo"] = imp.modelo + " (pandemia imputada)"
imp = imp.merge(d[["unique_id", "origem", "h"]].drop_duplicates(), on=["unique_id", "origem", "h"])   # mesmas previsões do teste

# ---------------- (1) a série do primeiro artigo
u = M[(M.geo == "Brasil") & (M.ativ == "Tecidos, vestuário e calçados")].index[0]
x = pd.concat([d[d.unique_id == u], imp[imp.unique_id == u]], ignore_index=True)
ref = x[x.modelo == "Ingênuo sazonal"].mase.mean()
t1 = x.groupby("modelo").agg(MAPE=("ape", "mean"), erro_mediano=("ape", "median"), mase=("mase", "mean"), n=("ape", "size"))
t1["erro_rel_ingenuo"] = t1.mase / ref
t1["MAPE_dezembro"] = x[x.data_alvo.dt.month == 12].groupby("modelo").ape.mean()
t1 = t1.drop(columns="mase").sort_values("MAPE")
t1.round(3).to_csv(f"{OUT}/p1_serie_artigo1.csv")
print(M.at[u, "serie"], "| previsões por modelo:", int(t1.n.iloc[0])); print(t1.round(2).to_string())

# ---------------- (2) imputar a pandemia muda o ETS e o ARIMA em todas as séries?
lin = []
for m in ("ETS", "ARIMA"):
    a = d[d.modelo == m].set_index(["unique_id", "origem", "h"]); b = imp[imp.modelo == f"{m} (pandemia imputada)"].set_index(["unique_id", "origem", "h"])
    j = a[["ape", "mase"]].join(b[["ape", "mase"]], rsuffix="_imp", how="inner")
    ms = j.groupby("unique_id")[["mase", "mase_imp"]].mean()
    lin.append(dict(modelo=m, MAPE_historico_bruto=j.ape.mean(), MAPE_pandemia_imputada=j.ape_imp.mean(),
                    razao_erro_imputado_sobre_bruto=np.exp(np.log(ms.mase_imp / ms.mase).mean()), pct_series_melhoram=100 * (ms.mase_imp < ms.mase).mean(),
                    MAPE_TVC_brutas=j[j.index.get_level_values(0).isin(M[M.ativ == "Tecidos, vestuário e calçados"].index)].ape.mean(),
                    MAPE_TVC_imputadas=j[j.index.get_level_values(0).isin(M[M.ativ == "Tecidos, vestuário e calçados"].index)].ape_imp.mean()))
t2 = pd.DataFrame(lin); t2.round(3).to_csv(f"{OUT}/p1_imputacao.csv", index=False); print(t2.round(3).to_string(index=False))

# ---------------- (3) erro relativo ao ingênuo por ano-alvo
d["ano"] = d.data_alvo.dt.year
lin = []
for a, g in list(d.groupby("ano")) + [("2022–2025", d[d.ano <= 2025])]:
    ps = g.groupby(["unique_id", "modelo"]).mase.mean().unstack()
    r = np.exp(np.log(ps.div(ps["Ingênuo sazonal"], axis=0)).mean())
    for m, v in r.items():
        lin.append(dict(ano_alvo=str(a), modelo=m, erro_rel_ingenuo=v, MAPE=g[g.modelo == m].ape.mean(), previsoes=int((g.modelo == m).sum())))
t3 = pd.DataFrame(lin); t3.round(4).to_csv(f"{OUT}/p1_por_ano_alvo.csv", index=False)
print(t3.pivot(index="modelo", columns="ano_alvo", values="erro_rel_ingenuo").round(3).to_string())
