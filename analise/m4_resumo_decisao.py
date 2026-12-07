"""Resumo da decisão de estoque nos dois bancos (serviço-alvo 90%): pedir a previsão, método tradicional, faixa dos
modelos, margem igual para todas as séries e margem calibrada pela incerteza, com IC por bootstrap das séries."""
import numpy as np, pandas as pd
from base import OUT
from sistema_util import banco_teste, banco_anual, combina, prepara, margens, custo_por_serie, compara
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
CFG = {"teste": (banco_teste, ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"]),
       "anual": (banco_anual, ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2 conjunto"])}
lin = []
for nb, (banco, membros) in CFG.items():
    D = banco(); S = prepara(combina(D, membros, "S")); N = prepara(combina(D, ["Ingênuo sazonal"], "N")); origens = np.sort(S.origem.unique())
    Qc = margens(S, origens, "incerteza"); Qf = margens(S, origens, "fixa"); Qn = margens(N, origens, "fixa")
    recs = {"teste 2023–2025": lambda X: X.origem.isin(origens[12:]).values} if nb == "teste" else \
           {"anual 2008–2026 sem 2020–21": lambda X: (X.data_alvo.dt.year.between(2008, 2026) & ~X.data_alvo.dt.year.isin([2020, 2021])).values,
            "anual 2020–2021": lambda X: X.data_alvo.dt.year.isin([2020, 2021]).values}
    t = 0.9
    for rot, f in recs.items():
        r = f(S); Sr = S[r].reset_index(drop=True); rn = f(N); Nr = N[rn].reset_index(drop=True)
        trad = custo_por_serie(Nr, Qn[t][rn], t)
        regras = {"pedir a previsão central": (Sr, Sr.prev.values), "tradicional: repetir o ano anterior + margem histórica": (Nr, Qn[t][rn]),
                  "faixa dos próprios modelos": (Sr, Sr.q90.values), "margem igual para todas as séries": (Sr, Qf[t][r]), "margem calibrada pela incerteza de cada série": (Sr, Qc[t][r])}
        fixa = custo_por_serie(Sr, Qf[t][r], t)
        for nome, (X, q) in regras.items():
            c = custo_por_serie(X, q, t); a, lo, hi, pm = compara(c, trad); b, lo2, hi2, _ = compara(c, fixa)
            lin.append(dict(banco=rot, regra=nome, custo_pct_vendas=c.mean(), servico=100 * (X.y.values <= q).mean(),
                            economia_vs_tradicional_pct=100 * (1 - a), IC_vs_tradicional=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}",
                            economia_vs_margem_fixa_pct=100 * (1 - b), IC_vs_margem_fixa=f"{100 * (1 - hi2):.1f} a {100 * (1 - lo2):.1f}"))
R = pd.DataFrame(lin); R.round(3).to_csv(f"{OUT}/m4_resumo_decisao.csv", index=False)
pd.set_option("display.width", 250); print(R.round(2).to_string(index=False))
