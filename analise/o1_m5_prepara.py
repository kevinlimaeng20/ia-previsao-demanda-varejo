"""Teste 5 (preparação): dados por produto e loja do Walmart (M5, 30.490 itens-loja, diário, jan/2011–mai/2016).
Agrega por semana Walmart (sábado a sexta), corta os zeros antes da primeira venda e sorteia uma amostra estratificada:
50 itens por loja × categoria (10 lojas × 3 categorias = 1.500 itens-loja) com ao menos 2 anos de vendas antes do teste.
Também monta o nível agregado loja × departamento (70 séries, todos os itens).
Amostra ampliada (segmentos novos, sorteados com outra semente, sem mudar a amostra original): até 1.000 itens-loja
por segmento, o mesmo número por loja × categoria, completado ao acaso (todos, se houver menos de 1.000); o tempo é contado a partir da primeira origem avaliada (a 13ª de 38):
  intermitente     — estabelecidos como os da amostra original, com intervalo médio entre vendas (ADI) de 1,32 semana
                     ou mais nas 52 semanas antes do teste (critério de Syntetos e Boylan);
  histórico curto  — primeira venda de 13 a 52 semanas antes da primeira origem avaliada;
  lançamento       — primeira venda menos de 13 semanas antes da primeira origem avaliada ou durante a avaliação.
Uma série entra numa origem quando já tem 13 semanas de histórico (coluna n_hist).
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
meta["segmento"] = ""
meta.loc[amostra, "segmento"] = "estabelecido"

# ---- segmentos novos
AV0 = corte + 25                                                             # índice da primeira origem avaliada
ULT = W.shape[1] - 5                                                         # índice da última origem
vivas = tem & (W[:, -52:].sum(axis=1) > 0)
sem_venda = (W[:, corte - 52:corte] > 0).sum(axis=1)
adi = 52 / np.maximum(sem_venda, 1)
cand = {"intermitente": ok & (adi >= 1.32) & (sem_venda >= 2),
        "histórico curto": vivas & (primeira >= AV0 - 52) & (primeira <= AV0 - 13),
        "lançamento": vivas & (primeira > AV0 - 13) & (primeira <= ULT - 12)}
rng2 = np.random.default_rng(2027)
CAND = {"estabelecido": (int(ok.sum()), int((meta.segmento == "estabelecido").sum()))}
for seg, c in cand.items():
    c = c & (meta.segmento.values == "")
    g_all = meta[c]
    if len(g_all) <= 1000:                                                   # poucos candidatos: entram todos
        esc = np.sort(g_all.index.values)
    else:                                                                    # mesmo número por loja × categoria, completado ao acaso
        n_cel = int(np.ceil(1000 / g_all.groupby(["store_id", "cat_id"]).ngroups))
        esc = []
        for _, g in g_all.groupby(["store_id", "cat_id"]):
            esc += list(rng2.choice(g.index.values, size=min(n_cel, len(g)), replace=False))
        if len(esc) > 1000:
            esc = list(rng2.choice(esc, size=1000, replace=False))
        elif len(esc) < 1000:
            resto = np.setdiff1d(g_all.index.values, esc)
            esc += list(rng2.choice(resto, size=1000 - len(esc), replace=False))
        esc = np.sort(esc)
    meta.loc[esc, "segmento"] = seg
    CAND[seg] = (int(c.sum()), len(esc))
    print(f"{seg}: {c.sum()} candidatos, {len(esc)} sorteados", flush=True)
amostra = np.sort(np.flatnonzero(meta.segmento.values != ""))
print("amostra ampliada:", len(amostra), "itens-loja", meta.loc[amostra].segmento.value_counts().to_dict())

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
P = pd.concat(lin, ignore_index=True).merge(meta[["unique_id", "item_id", "dept_id", "cat_id", "store_id", "state_id", "segmento"]], on="unique_id")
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
A["segmento"] = "loja-departamento"
T = pd.concat([P, A], ignore_index=True)
T = T.sort_values(["unique_id", "ds"]).reset_index(drop=True)
T["n_hist"] = T.groupby("unique_id").cumcount() + 1                         # semanas de histórico até a data (inclusive)
T.to_parquet(f"{OUT}/m5_semanal.parquet", index=False)
z = T[T.nivel == "item-loja"].groupby("unique_id").y.apply(lambda v: (v == 0).mean())
print(T.groupby("segmento").unique_id.nunique().to_dict(), "| linhas:", len(T))
zs = T[T.nivel == "item-loja"].groupby(["segmento", "unique_id"]).y.apply(lambda v: (v == 0).mean()).groupby("segmento").median()
print("% de semanas sem venda (mediana) por segmento:", zs.mul(100).round(1).to_dict())
vs = T[T.nivel == "item-loja"].groupby(["segmento", "unique_id"]).y.mean().groupby("segmento").median()
print("venda semanal média (mediana) por segmento:", vs.round(2).to_dict())
pd.DataFrame({"candidatos": {k: v[0] for k, v in CAND.items()}, "sorteados": {k: v[1] for k, v in CAND.items()},
              "venda_semanal_mediana": vs, "pct_semanas_sem_venda_mediana": 100 * zs}).round(2).rename_axis("segmento").to_csv(f"{OUT}/m5_segmentos.csv")
print("item-loja: % de semanas sem venda — mediana", round(100 * z.median(), 1), "| quartis", z.quantile([.25, .75]).mul(100).round(1).tolist())
print("venda semanal média por item-loja (mediana):", round(T[T.nivel == "item-loja"].groupby("unique_id").y.mean().median(), 2))
