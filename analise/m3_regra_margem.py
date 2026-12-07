"""Análise de sensibilidade (posterior ao m2): quando vale calibrar a margem?
No teste a faixa dos modelos era larga demais (cobria 94% para um alvo de 90%) e a calibração ajudou; na simulação anual
a faixa já estava calibrada e a calibração piorou um pouco. Regras testadas, sem olhar o futuro:
  modelos     — quantil da faixa dos próprios modelos;
  calibrada   — margem calibrada pela incerteza (sistema final do m2);
  média       — média das duas;
  condicional — usa a calibrada só se, nos alvos já observados, a faixa dos modelos errou a cobertura em mais de 2 pontos."""
import numpy as np
import pandas as pd
from base import OUT
from sistema_util import banco_teste, banco_anual, combina, prepara, margens, custo_por_serie, compara

ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
CFG = {"teste": (banco_teste, ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"]),
       "anual": (banco_anual, ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2 conjunto"])}
lin = []
for nome_b, (banco, membros) in CFG.items():
    S = prepara(combina(banco(), membros, "Sistema")); origens = np.sort(S.origem.unique())
    Qc = margens(S, origens, "incerteza"); hb = np.digitize(S.h.values, [4, 8])
    for t in (0.8, 0.9):
        qm = S[f"q{int(100 * t)}"].values; qc = Qc[t]
        qcond = np.full(len(S), np.nan)
        for o in origens:
            tr = (S.data_alvo <= o).values; te = (S.origem == o).values
            for b in range(3):
                mb = tr & (hb == b); mt = te & (hb == b)
                if mt.sum() == 0:
                    continue
                cob = (S.y.values[mb] <= qm[mb]).mean() if mb.sum() > 300 else np.nan
                qcond[mt] = qc[mt] if (np.isnan(cob) or abs(cob - t) > 0.02) else qm[mt]
        regras = {"faixa dos modelos": qm, "margem calibrada": qc, "média das duas": (qm + qc) / 2, "condicional (calibra se a faixa errou >2 pontos)": qcond}
        recs = {"teste 2023–2025": S.origem.isin(origens[12:]).values} if nome_b == "teste" else \
               {"anual 2008–2026 sem 2020–21": (S.data_alvo.dt.year.between(2008, 2026) & ~S.data_alvo.dt.year.isin([2020, 2021])).values,
                "anual 2022–2026": S.data_alvo.dt.year.between(2022, 2026).values}
        for rot, rows in recs.items():
            Sr = S[rows].reset_index(drop=True); base = custo_por_serie(Sr, qm[rows], t)
            for regra, q in regras.items():
                c = custo_por_serie(Sr, q[rows], t); razao, lo, hi, pm = compara(c, base)
                lin.append(dict(banco=rot, servico_alvo=t, regra=regra, custo=c.mean(), servico=100 * (Sr.y.values <= q[rows]).mean(),
                                economia_vs_faixa_pct=100 * (1 - razao), IC=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}"))
R = pd.DataFrame(lin); R.round(3).to_csv(f"{OUT}/m3_regra_margem.csv", index=False)
pd.set_option("display.width", 250); print(R.round(2).to_string(index=False))
