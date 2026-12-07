"""Sistema completo de ponta a ponta, com ablação passo a passo, em dois bancos de prova:
  teste  — 26 últimas origens mensais (jul/2023–ago/2025), 1 a 12 meses à frente (as 12 primeiras calibram);
  anual  — previsões feitas em cada dezembro, alvos de 2008 a 2026 (calibração só com anos anteriores).
Passos: (R0) método tradicional: repetir o ano anterior + margem histórica; (R1) combinação original do estudo com a faixa
dos modelos; (R2) + LightGBM com fatores; (R3) + Chronos-2 prevendo as séries em conjunto; (R4) + correção de viés
(método escolhido em 2008–2019); (R5) R3 + margem calibrada pela incerteza de cada série = sistema final.
Variantes enxutas, com a mesma margem calibrada, para quem não pode rodar tudo."""
import json
import numpy as np
import pandas as pd
from base import OUT, boot_ic
from sistema_util import (banco_teste, banco_anual, combina, prepara, fator_vies, aplica_vies, margens, avalia,
                          custo_por_serie, compara, TAUS, NIVEIS)

pd.set_option("display.width", 250)
VIES = json.load(open(f"{OUT}/m1_vies_escolha.json"))
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
EST = ["ETS", "Theta", "ARIMA"]
CFG = {
    "teste": dict(banco=banco_teste, orig=ORIG8, lgb=["LightGBM + fatores", "LightGBM + fatores sel."], c2="Chronos-2",
                  enxuto=EST + ["Chronos-2 conjunto", "LightGBM + fatores sel."]),
    "anual": dict(banco=banco_anual, orig=["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2"], lgb=[],
                  c2="Chronos-2", enxuto=EST + ["Chronos-2 conjunto", "LightGBM"]),
}
res, comp = [], []
for nome_b, cfg in CFG.items():
    D = cfg["banco"]()
    origens = np.sort(D.origem.unique())
    if nome_b == "teste":
        aval = D.origem.isin(origens[12:])
        recortes = {"teste 2023–2025": None}
    else:
        ano = D.data_alvo.dt.year
        recortes = {"anual 2008–2026 sem 2020–21": lambda S: S.data_alvo.dt.year.between(2008, 2026) & ~S.data_alvo.dt.year.isin([2020, 2021]),
                    "anual 2020–2021": lambda S: S.data_alvo.dt.year.isin([2020, 2021]),
                    "anual 2022–2026": lambda S: S.data_alvo.dt.year.between(2022, 2026)}
    sem_c2 = [m for m in cfg["orig"] if m != cfg["c2"]] if nome_b == "anual" else cfg["orig"]
    M10 = cfg["orig"] + cfg["lgb"]
    M11 = (sem_c2 + cfg["lgb"] + ["Chronos-2 conjunto"]) if nome_b == "anual" else (M10 + ["Chronos-2 conjunto"])
    SIS = {}
    naive = prepara(combina(D, ["Ingênuo sazonal"], "naive"))
    SIS["R0 Tradicional: repetir o ano anterior + margem histórica"] = (naive, margens(naive, origens, "fixa"))
    S1 = prepara(combina(D, cfg["orig"], "R1")); SIS["R1 Combinação original + faixa dos modelos"] = (S1, None)
    if cfg["lgb"]:
        S2 = prepara(combina(D, M10, "R2")); SIS["R2 + LightGBM com fatores"] = (S2, None)
    S3 = prepara(combina(D, M11, "R3")); SIS["R3 + Chronos-2 em conjunto"] = (S3, None)
    S4 = aplica_vies(S3, fator_vies(S3, VIES["metodo"], VIES["janela_meses"], origens))
    SIS[f"R4 + correção de viés ({VIES['metodo']})"] = (S4, None)
    SIS["R5 SISTEMA FINAL: R3 + margem calibrada pela incerteza"] = (S3, margens(S3, origens, "incerteza"))
    SIS["R5b R4 + margem calibrada (com correção de viés)"] = (S4, margens(S4, origens, "incerteza"))
    SIS["R5c R3 + margem igual para todas as séries"] = (S3, margens(S3, origens, "fixa"))
    for rot, membros in (("V1 Enxuto: ETS, Theta, ARIMA, Chronos-2 conjunto, LightGBM", cfg["enxuto"]),
                         ("V2 Sem LightGBM: ETS, Theta, ARIMA, Chronos-2 conjunto", EST + ["Chronos-2 conjunto"]),
                         ("V3 Só Chronos-2 conjunto", ["Chronos-2 conjunto"]), ("V4 Só estatísticos: ETS, Theta, ARIMA", EST)):
        Sv = prepara(combina(D, membros, rot)); SIS[rot + " + margem calibrada"] = (Sv, margens(Sv, origens, "incerteza"))
    print(nome_b, "sistemas montados", flush=True)
    for rot_rec, fsel in recortes.items():
        for nome, (S, Q) in SIS.items():
            rows = (S.origem.isin(origens[12:]) if fsel is None else fsel(S)).values
            Sr = S[rows].reset_index(drop=True); Qr = None if Q is None else {t: v[rows] for t, v in Q.items()}
            nr = naive[(naive.origem.isin(origens[12:]) if fsel is None else fsel(naive)).values]
            ref = (np.abs(nr.prev - nr.y) / nr.escala).groupby(nr.unique_id).mean()
            r, _ = avalia(Sr, Qr, nome, ref); r["banco"] = rot_rec; res.append(r)
        # comparações com IC (bootstrap das séries)
        def get(nome):
            S, Q = SIS[nome]; rows = (S.origem.isin(origens[12:]) if fsel is None else fsel(S)).values
            return S[rows].reset_index(drop=True), (None if Q is None else {t: v[rows] for t, v in Q.items()})
        fim = "R5 SISTEMA FINAL: R3 + margem calibrada pela incerteza"
        Sf, Qf = get(fim)
        for outro in ("R0 Tradicional: repetir o ano anterior + margem histórica", "R1 Combinação original + faixa dos modelos"):
            So, Qo = get(outro)
            for t in (0.8, 0.9):
                qo = Qo[t] if Qo is not None else So[f"q{int(100 * t)}"].values
                a = custo_por_serie(Sf, Qf[t], t); b = custo_por_serie(So, qo, t)
                razao, lo, hi, pm = compara(a, b)
                comp.append(dict(banco=rot_rec, comparacao=f"Sistema final × {outro}", medida=f"custo do estoque, serviço {int(100 * t)}%",
                                 economia_pct=100 * (1 - razao), IC_economia=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}", pct_series_melhoram=pm))
        for a_n, b_n in (("R3 + Chronos-2 em conjunto", "R1 Combinação original + faixa dos modelos"),
                         ("R3 + Chronos-2 em conjunto", "R0 Tradicional: repetir o ano anterior + margem histórica"),
                         (f"R4 + correção de viés ({VIES['metodo']})", "R3 + Chronos-2 em conjunto")):
            Sa, _ = get(a_n); Sb, _ = get(b_n)
            ma = (np.abs(Sa.prev - Sa.y) / Sa.escala).groupby(Sa.unique_id).mean(); mb = (np.abs(Sb.prev - Sb.y) / Sb.escala).groupby(Sb.unique_id).mean()
            lr = np.log(ma / mb); ic = boot_ic(lr.values)
            comp.append(dict(banco=rot_rec, comparacao=f"{a_n} × {b_n}", medida="erro da previsão (MASE)", economia_pct=100 * (1 - np.exp(lr.mean())),
                             IC_economia=f"{100 * (1 - np.exp(ic[1])):.1f} a {100 * (1 - np.exp(ic[0])):.1f}", pct_series_melhoram=100 * (ma < mb).mean()))
    # por fase da economia (anual): custo a 90% e erro
    if nome_b == "anual":
        REG = {"2008": [2008], "2009": [2009], "2010–14": range(2010, 2015), "2015–16": [2015, 2016], "2017–19": range(2017, 2020),
               "2020–21": [2020, 2021], "2022–26": range(2022, 2027)}
        lin = []
        for nome in ("R0 Tradicional: repetir o ano anterior + margem histórica", "R1 Combinação original + faixa dos modelos",
                     "R5 SISTEMA FINAL: R3 + margem calibrada pela incerteza", "V2 Sem LightGBM: ETS, Theta, ARIMA, Chronos-2 conjunto + margem calibrada"):
            S, Q = SIS[nome]
            for reg, anos in REG.items():
                rows = S.data_alvo.dt.year.isin(list(anos)).values
                r, _ = avalia(S[rows].reset_index(drop=True), None if Q is None else {t: v[rows] for t, v in Q.items()}, nome)
                lin.append(dict(fase=reg, sistema=nome, MAPE=r["MAPE"], custo_90=r.get("custo_90"), servico_90=r.get("servico_90"), cobertura80=r.get("cobertura80")))
        F = pd.DataFrame(lin); F.round(2).to_csv(f"{OUT}/m2_sistema_por_fase.csv", index=False)
        print(F.pivot(index="fase", columns="sistema", values="custo_90").loc[list(REG)].round(2).to_string())
        print(F.pivot(index="fase", columns="sistema", values="servico_90").loc[list(REG)].round(1).to_string())
R = pd.DataFrame(res)
cols = ["banco", "sistema", "MAPE", "MASE_rel_ingenuo", "pct_acima", "cobertura80", "perda_quantilica_pct", "custo_80", "servico_80", "custo_90", "servico_90", "custo_95", "servico_95"]
R[cols].round(3).to_csv(f"{OUT}/m2_sistema.csv", index=False)
C = pd.DataFrame(comp); C.round(2).to_csv(f"{OUT}/m2_sistema_comparacoes.csv", index=False)
for b, g in R.groupby("banco", sort=False):
    print("=====", b); print(g[cols[1:]].round(2).to_string(index=False))
print(C.round(1).to_string(index=False))
