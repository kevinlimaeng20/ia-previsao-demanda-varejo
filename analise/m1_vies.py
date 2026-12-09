"""Viés das previsões: diagnóstico e correção sem vazamento.
(1) Onde está o viés (modelo, horizonte, ano, atividade, mês do ano) no teste e na simulação ano a ano.
(2) Mudança da sazonalidade de novembro/dezembro (Black Friday) no varejo total do Brasil.
(3) Correções: fator multiplicativo aprendido com os erros dos alvos já observados (janela de 12 ou 36 meses),
    global, por horizonte, série, atividade, mês do ano e combinações. Escolha do método e da janela na simulação
    ano a ano 2008–2019; avaliação fora dessa escolha no teste (26 últimas origens) e na simulação 2022–2026."""
import json
import numpy as np
import pandas as pd
from base import OUT, painel, meta, boot_ic
from sistema_util import banco_teste, banco_anual, combina, prepara, fator_vies, aplica_vies, METODOS_VIES

pd.set_option("display.width", 250)
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
SIS_T = ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"]
SIS_A = ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2 conjunto"]
T = banco_teste(); A = banco_anual()
ST = prepara(combina(T, SIS_T, "Sistema")); SA = prepara(combina(A, SIS_A, "Sistema"))
OT = np.sort(ST.origem.unique()); OA = np.sort(SA.origem.unique())
print("teste:", len(ST), "linhas,", len(OT), "origens | anual:", len(SA), "linhas,", len(OA), "origens")

# ---------------- (1) diagnóstico
diag = []
for banco, D in (("teste", T), ("anual", A)):
    D = D.copy(); D["acima"] = D.q50 > D.y; D["epct"] = 100 * (D.q50 - D.y) / D.y
    if banco == "anual":
        D = D[~D.data_alvo.dt.year.isin([2020, 2021])]
    for m, g in D.groupby("modelo"):
        diag.append(dict(banco=banco, recorte="modelo", grupo=m, pct_acima=100 * g.acima.mean(), vies_mediano_pct=g.epct.median()))
for banco, S in (("teste", ST), ("anual", SA)):
    S = S.copy(); S["acima"] = S.prev > S.y; S["epct"] = 100 * (S.prev - S.y) / S.y; S["ano"] = S.data_alvo.dt.year
    for rec in ("h", "ano", "ativ", "mes", "nivel"):
        for k, g in S.groupby(rec):
            diag.append(dict(banco=banco, recorte=rec, grupo=k, pct_acima=100 * g.acima.mean(), vies_mediano_pct=g.epct.median()))
D = pd.DataFrame(diag); D.round(2).to_csv(f"{OUT}/m1_vies_diagnostico.csv", index=False)
for (b, r), g in D.groupby(["banco", "recorte"], sort=False):
    print(f"--- {b} | {r}"); print(g[["grupo", "pct_acima", "vies_mediano_pct"]].round(1).to_string(index=False))
viés_mes_ano = SA.assign(epct=100 * (SA.prev - SA.y) / SA.y, ano=SA.data_alvo.dt.year).pivot_table(index="ano", columns="mes", values="epct", aggfunc="median")
viés_mes_ano.round(2).to_csv(f"{OUT}/m1_vies_mes_ano_anual.csv")

# ---------------- (2) Black Friday: novembro ganhou peso, dezembro perdeu
p = painel(); M = meta(p)
bf = []
for u in M[M.nivel == "Brasil"].index:
    s = p[p.unique_id == u].set_index("data").valor
    for y in range(2000, 2026):
        try:
            bf.append(dict(ativ=M.at[u, "ativ"], ano=y, nov_sobre_out=s[f"{y}-11-01"] / s[f"{y}-10-01"], dez_sobre_nov=s[f"{y}-12-01"] / s[f"{y}-11-01"]))
        except KeyError:
            pass
BF = pd.DataFrame(bf); BF.round(4).to_csv(f"{OUT}/m1_black_friday.csv", index=False)
BF["periodo"] = pd.cut(BF.ano, [1999, 2009, 2015, 2025], labels=["2000–2009", "2010–2015", "2016–2025"])
print(BF.groupby(["ativ", "periodo"], observed=True)[["nov_sobre_out", "dez_sobre_nov"]].mean().unstack().round(3).to_string())

# ---------------- (3) correções
def mede(S, b, rows, base_rows=None):
    C = aplica_vies(S, b)
    x = C[rows]; s0 = S[rows]
    ms = (np.abs(x.prev - x.y) / x.escala).groupby(x.unique_id).mean(); mb = (np.abs(s0.prev - s0.y) / s0.escala).groupby(s0.unique_id).mean()
    lr = np.log(ms / mb); ic = boot_ic(lr.values)
    return dict(razao_MASE_vs_sem_correcao=np.exp(lr.mean()), IC_inf=np.exp(ic[0]), IC_sup=np.exp(ic[1]), pct_series_melhoram=100 * (ms < mb).mean(),
                MAPE=(100 * np.abs(x.prev - x.y) / x.y).mean(), pct_acima=100 * (x.prev > x.y).mean())

lin = []
anoA = SA.data_alvo.dt.year
REC_A = {"anual 2008–2019 (escolha)": anoA.between(2008, 2019), "anual 2022–2026": anoA.between(2022, 2026),
         "anual 2008–2026 sem 2020–21": anoA.between(2008, 2026) & ~anoA.isin([2020, 2021]), "anual 2020–2021": anoA.isin([2020, 2021])}
REC_T = {"teste (26 últimas origens)": ST.origem.isin(OT[12:])}
for jan in (12, 36):
    for met in METODOS_VIES:
        bA = fator_vies(SA, met, jan, OA); bT = fator_vies(ST, met, jan, OT)
        for rot, rows in REC_A.items():
            lin.append(dict(janela_meses=jan, metodo=met, recorte=rot, **mede(SA, bA, rows)))
        for rot, rows in REC_T.items():
            lin.append(dict(janela_meses=jan, metodo=met, recorte=rot, **mede(ST, bT, rows)))
        print(jan, met, flush=True)
R = pd.DataFrame(lin); R.round(4).to_csv(f"{OUT}/m1_vies_metodos.csv", index=False)
print(R.pivot_table(index=["janela_meses", "metodo"], columns="recorte", values="razao_MASE_vs_sem_correcao").round(3).to_string())
print(R.pivot_table(index=["janela_meses", "metodo"], columns="recorte", values="pct_acima").round(1).to_string())
esc = R[(R.recorte == "anual 2008–2019 (escolha)") & (R.metodo != "nenhum")].sort_values("razao_MASE_vs_sem_correcao").iloc[0]
json.dump({"metodo": esc.metodo, "janela_meses": int(esc.janela_meses)}, open(f"{OUT}/m1_vies_escolha.json", "w"))
print("escolhido em 2008–2019:", esc.metodo, int(esc.janela_meses))
print(R[(R.metodo == esc.metodo) & (R.janela_meses == esc.janela_meses)].round(3).to_string())

# ---------------- (4) resumos citados no relatório
# % de meses em que a previsão do sistema ficou acima do real na simulação ano a ano (alvos de 2008 a 2026)
anoS = SA.data_alvo.dt.year
res4 = {f"anual 2008–2026": 100 * (SA.prev > SA.y)[anoS.between(2008, 2026)].mean(),
        f"anual 2008–2026 sem 2020–21": 100 * (SA.prev > SA.y)[anoS.between(2008, 2026) & ~anoS.isin([2020, 2021])].mean()}
pd.Series(res4, name="pct_acima").round(2).to_csv(f"{OUT}/m1_pct_acima_periodo.csv")
print({k: round(v, 1) for k, v in res4.items()})
# corrigir só a forma sazonal (janela de 12 meses): erro por mês do ano no teste (26 últimas origens), com e sem correção
bF = fator_vies(ST, "forma_mes", 12, OT); CF = aplica_vies(ST, bF); rows = ST.origem.isin(OT[12:])
fm = pd.DataFrame({"mes": ST.mes[rows], "sem_correcao": (100 * (ST.prev - ST.y).abs() / ST.y)[rows],
                   "com_correcao_forma": (100 * (CF.prev - CF.y).abs() / CF.y)[rows]}).groupby("mes").mean()
fm.round(3).to_csv(f"{OUT}/m1_forma_sazonal_por_mes.csv"); print(fm.round(2).to_string())
