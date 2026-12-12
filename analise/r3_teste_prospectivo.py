"""Teste prospectivo congelado e sistema pré-especificado × sistema completo.

Tudo o que o estudo escolheu (modelos, hiperparâmetros, membros das combinações, regras de pedido) ficou congelado como
estava; os modelos rodaram de novo nas origens de ago/2025 a ago/2026 sobre o painel de 17/10/2026 (codigo/roda_prospectivo.sh).
Os alvos novos, setembro e outubro de 2026, vêm da safra de 11/12/2026 (r1_safra_nova.py) e nunca entraram em nenhuma
escolha do estudo: são 23 previsões por série e modelo (12 para setembro, de 12 a 1 mês à frente; 11 para outubro).
(1) Conferência de reprodução: a origem ago/2025, refeita agora, contra as previsões guardadas do teste.
(2) Precisão nos alvos novos, com IC por reamostragem das séries e das atividades (choques comuns às séries da mesma
    atividade); só dois meses-alvo, portanto um teste curto, sem como separar o choque comum desses meses.
(3) Decisão de estoque a 90%, nas 26 origens avaliadas do teste e nos alvos novos:
    pré-especificado = combinação dos 8 modelos da parte 1 (membros escolhidos na validação), pedido no próprio quantil
    de 90% (regra do jornaleiro da parte 1); exploratório = escolhas feitas olhando o teste (margem pela incerteza,
    fatores externos, Chronos-2 em conjunto); baseline operacional = ETS com margem calibrada nos próprios erros,
    como em softwares de planejamento; tradicional = ingênuo sazonal com margem histórica.
Uso: python analise/r3_teste_prospectivo.py
Saídas: r3_reproducao.csv, r3_precisao_prospectiva.csv, r3_comparacoes_prospectivas.csv, r3_decisao.csv"""
import numpy as np
import pandas as pd
from base import OUT, NOMES, ARQ_TESTE, painel, meta, QCOLS
from sistema_util import K, ESC, banco_teste, banco_anual, combina, prepara, margens, custo_por_serie, compara

P = painel(); M = meta(P)
ATIV = M.ativ
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
SIST = ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"]
ALVOS_NOVOS = [pd.Timestamp("2026-09-01"), pd.Timestamp("2026-10-01")]
O_CONF = pd.Timestamp("2025-08-01")
T = 0.9

# ---------------------------------------------------------------- previsões
def le(arqs, c2):
    d = pd.concat([pd.read_parquet(f"previsoes/{f}") for f in arqs] + [pd.read_parquet(f"{OUT}/{c2}")], ignore_index=True)
    d["origem"] = pd.to_datetime(d.origem); d["data_alvo"] = pd.to_datetime(d.data_alvo)
    d["modelo"] = d.modelo.map(NOMES).fillna(d.modelo)
    d[QCOLS] = np.sort(d[QCOLS].values, axis=1)
    return d[K + ["modelo"] + QCOLS]


DP = le([f.replace(".parquet", "_prosp.parquet") for f in ARQ_TESTE], "c2_cruzado_prosp.parquet")
DT = le(ARQ_TESTE, "c2_cruzado.parquet")

# ---------------------------------------------------------------- (1) reprodução da origem ago/2025
a = DP[DP.origem == O_CONF].merge(DT[DT.origem == O_CONF], on=K + ["modelo"], suffixes=("_novo", "_guardado"))
lin = []
for m, g in a.groupby("modelo"):
    novo = g[[c + "_novo" for c in QCOLS]].values; velho = g[[c + "_guardado" for c in QCOLS]].values
    rel = np.abs(novo - velho) / np.abs(velho)
    lin.append(dict(modelo=m, previsoes=len(g), dif_rel_max_pct=100 * rel.max(), dif_rel_media_pct=100 * rel.mean(),
                    pct_identicas=100 * (rel.max(axis=1) < 1e-6).mean(), dif_rel_mediana_q50_pct=100 * np.median(rel[:, 4])))
R1 = pd.DataFrame(lin).sort_values("dif_rel_max_pct")
R1.to_csv(f"{OUT}/r3_reproducao.csv", index=False)
print("Reprodução da origem ago/2025:\n", R1.round(6).to_string(index=False))

# ---------------------------------------------------------------- valores reais: painel congelado até ago/2026, safra nova depois
novo = pd.read_csv("dados/safra_2026-12-11/painel_pmc.csv", parse_dates=["data"])
novo["unique_id"] = novo.serie.map(P.drop_duplicates("serie").set_index("serie").unique_id)
assert novo.unique_id.notna().all()
REAL = pd.concat([P.set_index(["unique_id", "data"]).valor,
                  novo[novo.data.isin(ALVOS_NOVOS)].set_index(["unique_id", "data"]).valor])


def completa(d):
    d = d.copy()
    d["y"] = REAL.reindex(list(zip(d.unique_id, d.data_alvo))).values
    d["escala"] = [ESC[u].get(o) for u, o in zip(d.unique_id, d.origem)]
    return d


DPp = completa(DP[DP.origem > O_CONF])


def com_sistemas(d):
    """Acrescenta a combinação dos 8 modelos e o sistema completo (mediana de cada quantil) e as medidas de erro."""
    for nome, membros in (("Combinação dos 8 modelos", ORIG8), ("Sistema completo (11 modelos)", SIST)):
        x = d[d.modelo.isin(membros)]
        n = x.groupby(K).modelo.nunique()
        c = x.groupby(K)[QCOLS].median()[n == len(membros)].reset_index()
        c[QCOLS] = np.sort(c[QCOLS].values, axis=1)
        d = pd.concat([d, completa(c.assign(modelo=nome))], ignore_index=True)
    d["ape"] = 100 * np.abs(d.q50 - d.y) / d.y
    d["mase"] = np.abs(d.q50 - d.y) / d.escala
    d["dentro80"] = (d.y >= d.q10) & (d.y <= d.q90)
    return d


def erro_relativo(d):
    ms = d.groupby(["modelo", "unique_id"]).mase.mean().unstack(0)
    return ms, ms.div(ms["Ingênuo sazonal"], axis=0)


# ---------------------------------------------------------------- (2) precisão nos alvos novos
X = com_sistemas(DPp[DPp.data_alvo.isin(ALVOS_NOVOS)])
ms, rel = erro_relativo(X)


def ic_cluster(v, grupos, n=1000, seed=2026):
    """IC 95% da média de v reamostrando grupos inteiros (atividades)."""
    rng = np.random.default_rng(seed); g = grupos.reindex(v.index).values; nomes = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in nomes}; vv = v.values; b = []
    for _ in range(n):
        s = rng.choice(nomes, len(nomes)); ii = np.concatenate([idx[k] for k in s]); b.append(vv[ii].mean())
    return np.percentile(b, [2.5, 97.5])


# erro relativo no teste original (38 origens), para comparar a ordem dos modelos
_, rel_t = erro_relativo(com_sistemas(completa(DT)))
rel_teste = np.exp(np.log(rel_t).mean())
# erro relativo por faixa de horizonte: a 1-3 meses e a 4-12 meses (a desaceleração de 2026 pesa nos horizontes longos)
_, rel_c = erro_relativo(X[X.h <= 3]); _, rel_l = erro_relativo(X[X.h >= 4])
gm = lambda r, m: np.exp(np.log(r[m].dropna()).mean())
lin = []
for m, g in X.groupby("modelo"):
    lr = np.log(rel[m].dropna())
    lo, hi = np.exp(ic_cluster(lr, ATIV))
    lin.append(dict(modelo=m, previsoes=len(g), MAPE=g.ape.mean(), erro_mediano=g.ape.median(), dentro5=100 * (g.ape <= 5).mean(),
                    dentro10=100 * (g.ape <= 10).mean(), cobertura80=100 * g.dentro80.mean(), erro_rel_ingenuo=np.exp(lr.mean()),
                    IC_atividades=f"{lo:.3f} a {hi:.3f}", erro_rel_h1a3=gm(rel_c, m), erro_rel_h4a12=gm(rel_l, m),
                    vies_pct=100 * ((g.q50 - g.y) / g.y).mean(), erro_rel_ingenuo_teste_38=rel_teste.get(m, np.nan)))
R2 = pd.DataFrame(lin).sort_values("erro_rel_ingenuo")
R2.to_csv(f"{OUT}/r3_precisao_prospectiva.csv", index=False)
ok = R2.dropna(subset=["erro_rel_ingenuo_teste_38"])
print("\nPrecisão nos alvos de set e out/2026:\n", R2.round(3).to_string(index=False))
print("correlação de postos (Spearman) entre o teste e o prospectivo:",
      round(ok.erro_rel_ingenuo.rank().corr(ok.erro_rel_ingenuo_teste_38.rank()), 3), "em", len(ok), "modelos")

PARES = [("Combinação dos 8 modelos", "ARIMA"), ("LightGBM + fatores", "ARIMA"), ("Chronos-2", "ARIMA"), ("Moirai 2.0", "ARIMA"),
         ("Chronos-2", "LightGBM + fatores"), ("Combinação dos 8 modelos", "LightGBM + fatores"), ("LightGBM + fatores", "LightGBM"),
         ("Sistema completo (11 modelos)", "Combinação dos 8 modelos"), ("Chronos-2 conjunto", "Chronos-2")]
lin = []
for a_, b_ in PARES:
    v = np.log(ms[a_] / ms[b_]).dropna()
    rng = np.random.default_rng(2026); bs = [v.values[rng.integers(0, len(v), len(v))].mean() for _ in range(1000)]
    lo, hi = np.exp(np.percentile(bs, [2.5, 97.5])); lo2, hi2 = np.exp(ic_cluster(v, ATIV))
    lin.append(dict(A=a_, B=b_, razao=np.exp(v.mean()), IC_series=f"{lo:.3f} a {hi:.3f}", IC_atividades=f"{lo2:.3f} a {hi2:.3f}",
                    pct_series_A_melhor=100 * (v < 0).mean()))
R3 = pd.DataFrame(lin); R3.to_csv(f"{OUT}/r3_comparacoes_prospectivas.csv", index=False)
print("\nComparações pareadas nos alvos novos:\n", R3.round(3).to_string(index=False))

# ---------------------------------------------------------------- (3) decisão de estoque a 90%
DTb = banco_teste()
D = pd.concat([DTb, DPp[DTb.columns]], ignore_index=True)
origens = np.sort(D.origem.unique()); orig_teste = np.sort(DTb.origem.unique())
N = prepara(combina(D, ["Ingênuo sazonal"], "N")); Qn = margens(N, origens, "fixa")
E = prepara(combina(D, ["ETS"], "ETS")); Qe = margens(E, origens, "fixa")
S8 = prepara(combina(D, ORIG8, "S8")); Q8 = margens(S8, origens, "incerteza")
S11 = prepara(combina(D, SIST, "S11")); Q11 = margens(S11, origens, "incerteza"); Q11f = margens(S11, origens, "fixa")
RECORTES = {"teste (26 origens)": lambda X: X.origem.isin(orig_teste[12:]).values,
            "prospectivo (set e out/2026)": lambda X: (X.origem > O_CONF).values & X.data_alvo.isin(ALVOS_NOVOS).values}
lin = []
for rot, f in RECORTES.items():
    rN = f(N); trad = custo_por_serie(N[rN], Qn[T][rN], T)
    rE = f(E); base_op = custo_por_serie(E[rE], Qe[T][rE], T)
    regras = {"tradicional: ingênuo sazonal + margem histórica": (N, Qn[T]),
              "baseline operacional: ETS + margem dos próprios erros": (E, Qe[T]),
              "pré-especificado: combinação dos 8, pedido no próprio quantil": (S8, S8.q90.values),
              "combinação dos 8 + margem pela incerteza": (S8, Q8[T]),
              "sistema completo + margem igual": (S11, Q11f[T]),
              "sistema completo + margem pela incerteza": (S11, Q11[T]),
              "sistema completo, pedido na previsão central": (S11, S11.prev.values)}
    for nome, (Xs, q) in regras.items():
        r = f(Xs); Xr = Xs[r]; qr = q[r]
        c = custo_por_serie(Xr, qr, T)
        a1, lo1, hi1, _ = compara(c, trad); a2, lo2, hi2, _ = compara(c, base_op)
        ca, ta = c.align(trad, join="inner")
        rng = np.random.default_rng(2026); g = ATIV.reindex(ca.index).values; nomes = np.unique(g)
        idx = {k: np.flatnonzero(g == k) for k in nomes}; bs = []
        for _ in range(1000):
            ii = np.concatenate([idx[k] for k in rng.choice(nomes, len(nomes))]); bs.append(ca.values[ii].mean() / ta.values[ii].mean())
        lo4, hi4 = np.percentile(bs, [2.5, 97.5])
        lin.append(dict(recorte=rot, regra=nome, previsoes=int(r.sum()), custo_pct_vendas=c.mean(), servico=100 * (Xr.y.values <= qr).mean(),
                        economia_vs_tradicional=100 * (1 - a1), IC_series=f"{100 * (1 - hi1):.1f} a {100 * (1 - lo1):.1f}",
                        IC_atividades=f"{100 * (1 - hi4):.1f} a {100 * (1 - lo4):.1f}",
                        economia_vs_baseline_ETS=100 * (1 - a2), IC_vs_ETS=f"{100 * (1 - hi2):.1f} a {100 * (1 - lo2):.1f}"))
# simulação ano a ano (alvos de 2008 a 2026, sem 2020-2021): referência operacional também ali
DA = banco_anual(); oa = np.sort(DA.origem.unique())
SIM8 = ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2 conjunto"]
Na = prepara(combina(DA, ["Ingênuo sazonal"], "N")); Qna = margens(Na, oa, "fixa")
Ea = prepara(combina(DA, ["ETS"], "ETS")); Qea = margens(Ea, oa, "fixa")
Sa = prepara(combina(DA, SIM8, "S")); Qsa = margens(Sa, oa, "incerteza")
fa = lambda X: (X.data_alvo.dt.year.between(2008, 2026) & ~X.data_alvo.dt.year.isin([2020, 2021])).values
rot = "simulação (alvos 2008–2026 sem 2020–21)"
trad = custo_por_serie(Na[fa(Na)], Qna[T][fa(Na)], T); base_op = custo_por_serie(Ea[fa(Ea)], Qea[T][fa(Ea)], T)
for nome, (Xs, q) in {"tradicional: ingênuo sazonal + margem histórica": (Na, Qna[T]),
                      "baseline operacional: ETS + margem dos próprios erros": (Ea, Qea[T]),
                      "sistema da simulação, pedido no próprio quantil": (Sa, Sa.q90.values),
                      "sistema da simulação + margem pela incerteza": (Sa, Qsa[T])}.items():
    r = fa(Xs); Xr = Xs[r]; qr = q[r]; c = custo_por_serie(Xr, qr, T)
    a1, lo1, hi1, _ = compara(c, trad); a2, lo2, hi2, _ = compara(c, base_op)
    ca, ta = c.align(trad, join="inner")
    rng = np.random.default_rng(2026); g = ATIV.reindex(ca.index).values; nomes = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in nomes}; bs = []
    for _ in range(1000):
        ii = np.concatenate([idx[k] for k in rng.choice(nomes, len(nomes))]); bs.append(ca.values[ii].mean() / ta.values[ii].mean())
    lo4, hi4 = np.percentile(bs, [2.5, 97.5])
    lin.append(dict(recorte=rot, regra=nome, previsoes=int(r.sum()), custo_pct_vendas=c.mean(), servico=100 * (Xr.y.values <= qr).mean(),
                    economia_vs_tradicional=100 * (1 - a1), IC_series=f"{100 * (1 - hi1):.1f} a {100 * (1 - lo1):.1f}",
                    IC_atividades=f"{100 * (1 - hi4):.1f} a {100 * (1 - lo4):.1f}",
                    economia_vs_baseline_ETS=100 * (1 - a2), IC_vs_ETS=f"{100 * (1 - hi2):.1f} a {100 * (1 - lo2):.1f}"))
R4 = pd.DataFrame(lin); R4.to_csv(f"{OUT}/r3_decisao.csv", index=False)
pd.set_option("display.width", 250)
print("\nDecisão de estoque a 90%:\n", R4.round(2).to_string(index=False))
