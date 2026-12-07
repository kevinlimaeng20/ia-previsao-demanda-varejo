"""Teste 5 (preparação): dados por produto e loja do Walmart (M5, 30.490 itens-loja, diário, jan/2011–mai/2016).
Agrega por semana Walmart (sábado a sexta), corta os zeros antes da primeira venda e sorteia uma amostra estratificada:
50 itens por loja × categoria (10 lojas × 3 categorias = 1.500 itens-loja) com ao menos 2 anos de vendas antes do teste.
Também monta o nível agregado loja × departamento (70 séries, todos os itens).
Covariáveis por semana: preço do item, eventos do calendário por tipo e dias de SNAP (vale-alimentação) do estado.
Uso: python analise/o1_m5_prepara.py <pasta com os CSVs do M5>"""
import sys
import numpy as np
import pandas as pd
from base import OUT

PASTA = sys.argv[1]
rng = np.random.default_rng(2026)
cal = pd.read_csv(f"{PASTA}/calendar.csv", parse_dates=["date"])
vendas = pd.read_csv(f"{PASTA}/sales_train_evaluation.csv")
dias = [c for c in vendas.columns if c.startswith("d_")]
cal = cal.iloc[:len(dias)].copy()
semanas = cal.groupby("wm_yr_wk").agg(inicio=("date", "min"), n=("date", "size")).reset_index()
semanas = semanas[semanas.n == 7].reset_index(drop=True)                    # só semanas completas
cal = cal[cal.wm_yr_wk.isin(semanas.wm_yr_wk)]
idx = cal.index.values                                                       # dias das semanas completas, em ordem
M = vendas[dias].values[:, idx].astype(np.int32)
inicio_sem = np.r_[0, np.flatnonzero(np.diff(cal.wm_yr_wk.values)) + 1]
W = np.add.reduceat(M, inicio_sem, axis=1)                                   # itens-loja × semanas
print("itens-loja:", W.shape[0], "| semanas:", W.shape[1], "| de", semanas.inicio.min().date(), "a", semanas.inicio.max().date())

meta = vendas[["item_id", "dept_id", "cat_id", "store_id", "state_id"]].copy()
meta["unique_id"] = meta.item_id + "__" + meta.store_id
primeira = (W > 0).argmax(axis=1); tem = (W > 0).any(axis=1)
N_TESTE = 76 + 4                                                             # semanas de teste + horizonte
corte = W.shape[1] - N_TESTE
ok = tem & (primeira <= corte - 104) & (W[:, -52:].sum(axis=1) > 0)
meta["ok"] = ok; meta["primeira"] = primeira
amostra = []
for (loja, cat), g in meta[meta.ok].groupby(["store_id", "cat_id"]):
    amostra += list(rng.choice(g.index.values, size=min(50, len(g)), replace=False))
amostra = np.sort(amostra)
print("amostra:", len(amostra), "itens-loja")

# eventos e SNAP por semana
cal["sport"] = ((cal.event_type_1 == "Sporting") | (cal.event_type_2 == "Sporting")).astype(int)
for tipo in ("Cultural", "National", "Religious"):
    cal[tipo.lower()] = ((cal.event_type_1 == tipo) | (cal.event_type_2 == tipo)).astype(int)
ev = cal.groupby("wm_yr_wk")[["sport", "cultural", "national", "religious", "snap_CA", "snap_TX", "snap_WI"]].sum().reset_index()
ev = ev.merge(semanas[["wm_yr_wk", "inicio"]], on="wm_yr_wk")

# painel item-loja
lin = []
for i in amostra:
    p0 = primeira[i]
    lin.append(pd.DataFrame({"unique_id": meta.at[i, "unique_id"], "wm_yr_wk": semanas.wm_yr_wk.values[p0:], "y": W[i, p0:]}))
P = pd.concat(lin, ignore_index=True).merge(meta[["unique_id", "item_id", "dept_id", "cat_id", "store_id", "state_id"]], on="unique_id")
precos = pd.read_csv(f"{PASTA}/sell_prices.csv")
ids = meta.loc[amostra]
precos = precos.merge(ids[["item_id", "store_id"]].drop_duplicates(), on=["item_id", "store_id"])
P = P.merge(precos, on=["store_id", "item_id", "wm_yr_wk"], how="left")
P = P.merge(ev, on="wm_yr_wk", how="left")
P["snap"] = np.select([P.state_id == "CA", P.state_id == "TX"], [P.snap_CA, P.snap_TX], P.snap_WI)
P = P.drop(columns=["snap_CA", "snap_TX", "snap_WI"]).rename(columns={"inicio": "ds"})
P["nivel"] = "item-loja"

# nível agregado: loja × departamento, todos os itens
A = []
for (loja, dep), g in meta.groupby(["store_id", "dept_id"]):
    s = W[g.index.values].sum(axis=0)
    A.append(pd.DataFrame({"unique_id": f"{dep}__{loja}", "wm_yr_wk": semanas.wm_yr_wk.values, "y": s, "item_id": "", "dept_id": dep,
                           "cat_id": g.cat_id.iloc[0], "store_id": loja, "state_id": g.state_id.iloc[0]}))
A = pd.concat(A, ignore_index=True).merge(ev, on="wm_yr_wk", how="left")
A["snap"] = np.select([A.state_id == "CA", A.state_id == "TX"], [A.snap_CA, A.snap_TX], A.snap_WI)
A = A.drop(columns=["snap_CA", "snap_TX", "snap_WI"]).rename(columns={"inicio": "ds"}); A["sell_price"] = np.nan; A["nivel"] = "loja-departamento"
T = pd.concat([P, A], ignore_index=True)
T.to_parquet(f"{OUT}/m5_semanal.parquet", index=False)
z = T[T.nivel == "item-loja"].groupby("unique_id").y.apply(lambda v: (v == 0).mean())
print(T.groupby("nivel").unique_id.nunique().to_dict(), "| linhas:", len(T))
print("item-loja: % de semanas sem venda — mediana", round(100 * z.median(), 1), "| quartis", z.quantile([.25, .75]).mul(100).round(1).tolist())
print("venda semanal média por item-loja (mediana):", round(T[T.nivel == "item-loja"].groupby("unique_id").y.mean().median(), 2))
