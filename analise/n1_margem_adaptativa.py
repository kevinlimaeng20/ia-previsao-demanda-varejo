"""Teste 1 (disruptivo): margem adaptativa, inspirada no conformal adaptativo (ACI, Gibbs & Candès, 2021).
Problema: a margem calibrada com todos os erros passados ganhou no teste (faixa dos modelos larga demais) e perdeu na
simulação anual (faixa já certa). A margem adaptativa corrige a si mesma conforme erra: a cada novo mês observado,
se faltou produto mais vezes que o previsto, a margem sobe; se faltou menos, desce. Feedback com atraso respeitado:
só entram alvos já observados, julgados com a margem que estava em uso quando a previsão foi feita.
Variantes (por faixa de horizonte 1–3, 4–7, 8–12 meses):
  ACI-nível  — ajusta o nível do quantil dos erros passados (a margem calibrada vira adaptativa);
  ACI-faixa  — desloca a faixa dos próprios modelos (começa nela, ajusta só se ela errar);
  janela móvel — margem calibrada só com os erros recentes (24 meses no teste, 3 anos na simulação).
O passo de ajuste (velocidade por ano) é escolhido na simulação 2008–2019 e avaliado fora dela: teste 2023–2025 e 2022–2026."""
import numpy as np
import pandas as pd
from base import OUT
from sistema_util import banco_teste, banco_anual, combina, prepara, margens, custo_por_serie, compara

pd.set_option("display.width", 250)
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
CFG = {"teste": (banco_teste, ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"], 12, 24),
       "anual": (banco_anual, ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M", "TimesFM 2.5", "Chronos-2 conjunto"], 1, 36)}
TAUS = (0.8, 0.9)
GRADE = {"nivel": [0.25, 0.5, 1.0, 2.0], "faixa": [1.0, 2.0, 4.0, 8.0]}


def adaptativa(S, origens, t, inicio, modo, gamma_ano, passos_ano):
    hb = np.digitize(S.h.values, [4, 8]); s = ((S.y / S.prev - 1) / S.larg).values
    k_usado = np.full(len(S), np.nan); g = gamma_ano / passos_ano
    estado = {b: (t if modo == "nivel" else 0.0) for b in range(3)}
    krow = ((S[f"q{int(100 * t)}"] / S.prev - 1) / S.larg).values if modo == "faixa" else None
    anterior = None
    for o in origens:
        if o >= inicio and anterior is not None:            # 1) aprende com os alvos que acabaram de ser observados
            novo = ((S.data_alvo > anterior) & (S.data_alvo <= o)).values & ~np.isnan(k_usado)
            for b in range(3):
                m = novo & (hb == b)
                if m.sum():
                    estado[b] += g * ((s[m] > k_usado[m]).mean() - (1 - t))
        if o >= inicio:                                     # 2) define a margem das previsões desta origem
            te = (S.origem == o).values; tr = (S.data_alvo <= o).values
            for b in range(3):
                mt = te & (hb == b); mb = tr & (hb == b); mb = mb if mb.sum() > 300 else tr
                if mt.sum() == 0 or mb.sum() == 0:
                    continue
                k_usado[mt] = np.quantile(s[mb], np.clip(estado[b], 0.5, 0.995)) if modo == "nivel" else krow[mt] + estado[b]
        anterior = o
    return S.prev.values * (1 + k_usado * S.larg.values)


def janela_movel(S, origens, t, meses):
    hb = np.digitize(S.h.values, [4, 8]); s = ((S.y / S.prev - 1) / S.larg).values; k = np.full(len(S), np.nan)
    for o in origens:
        tr = ((S.data_alvo <= o) & (S.data_alvo > o - pd.DateOffset(months=meses))).values; te = (S.origem == o).values
        for b in range(3):
            mt = te & (hb == b); mb = tr & (hb == b); mb = mb if mb.sum() > 300 else tr
            if mt.sum() and mb.sum():
                k[mt] = np.quantile(s[mb], t)
    return S.prev.values * (1 + k * S.larg.values)


res, esc = [], {}
D = {}
for nb, (banco, membros, passos, jan) in CFG.items():
    X = banco(); S = prepara(combina(X, membros, "S")); N = prepara(combina(X, ["Ingênuo sazonal"], "N"))
    origens = np.sort(S.origem.unique()); inicio = origens[12] if nb == "teste" else origens[1]
    E = margens(S, origens, "incerteza"); Nq = margens(N, origens, "fixa")
    D[nb] = (S, N, origens, inicio, passos, jan, E, Nq)
# escolha do passo na simulação 2008–2019 (custo médio nos níveis 80% e 90%)
S, N, origens, inicio, passos, jan, E, Nq = D["anual"]
sel = S.data_alvo.dt.year.between(2008, 2019).values
for modo, grade in GRADE.items():
    custos = {}
    for gm in grade:
        custos[gm] = np.mean([custo_por_serie(S[sel].reset_index(drop=True), adaptativa(S, origens, t, inicio, modo, gm, passos)[sel], t).mean() for t in TAUS])
    esc[modo] = min(custos, key=custos.get)
    print("escolha", modo, {k: round(v, 4) for k, v in custos.items()}, "->", esc[modo], flush=True)
# avaliação
for nb, (S, N, origens, inicio, passos, jan, E, Nq) in D.items():
    recs = {"teste 2023–2025": S.origem.isin(origens[12:]).values} if nb == "teste" else \
           {"anual 2008–2019 (escolha do passo)": S.data_alvo.dt.year.between(2008, 2019).values,
            "anual 2022–2026": S.data_alvo.dt.year.between(2022, 2026).values,
            "anual 2008–2026 sem 2020–21": (S.data_alvo.dt.year.between(2008, 2026) & ~S.data_alvo.dt.year.isin([2020, 2021])).values}
    for t in TAUS:
        regras = {"faixa dos modelos": S[f"q{int(100 * t)}"].values, "margem calibrada (estática)": E[t],
                  "janela móvel": janela_movel(S, origens, t, jan),
                  "ACI-nível (margem calibrada adaptativa)": adaptativa(S, origens, t, inicio, "nivel", esc["nivel"], passos),
                  "ACI-faixa (faixa dos modelos com ajuste adaptativo)": adaptativa(S, origens, t, inicio, "faixa", esc["faixa"], passos)}
        for rot, rows in recs.items():
            Sr = S[rows].reset_index(drop=True)
            rn = (N.origem.isin(origens[12:]).values if nb == "teste" else
                  N.data_alvo.dt.year.between(*((2008, 2019) if "2019" in rot else (2022, 2026) if "2022" in rot else (2008, 2026))).values & (~N.data_alvo.dt.year.isin([2020, 2021]).values if "sem" in rot else True))
            trad = custo_por_serie(N[rn].reset_index(drop=True), Nq[t][rn], t)
            base_faixa = custo_por_serie(Sr, regras["faixa dos modelos"][rows], t); base_E = custo_por_serie(Sr, E[t][rows], t)
            for nome, q in regras.items():
                c = custo_por_serie(Sr, q[rows], t)
                a, a1, a2, _ = compara(c, base_faixa); b, b1, b2, _ = compara(c, base_E); d, d1, d2, _ = compara(c, trad)
                anos = Sr.data_alvo.dt.year
                serv_ano = pd.Series(Sr.y.values <= q[rows]).groupby(anos.values).mean() * 100
                res.append(dict(banco=rot, servico_alvo=t, regra=nome, custo=c.mean(), servico=100 * (Sr.y.values <= q[rows]).mean(),
                                desvio_servico_anual=np.sqrt(((serv_ano - 100 * t) ** 2).mean()),
                                economia_vs_faixa=100 * (1 - a), IC_vs_faixa=f"{100 * (1 - a2):.1f} a {100 * (1 - a1):.1f}",
                                economia_vs_estatica=100 * (1 - b), IC_vs_estatica=f"{100 * (1 - b2):.1f} a {100 * (1 - b1):.1f}",
                                economia_vs_tradicional=100 * (1 - d), IC_vs_tradicional=f"{100 * (1 - d2):.1f} a {100 * (1 - d1):.1f}"))
R = pd.DataFrame(res); R.round(3).to_csv(f"{OUT}/n1_margem_adaptativa.csv", index=False)
pd.Series(esc).to_csv(f"{OUT}/n1_passo_escolhido.csv")
print(R.round(2).to_string(index=False))

# arrependimento: % de custo acima da melhor regra em cada banco e nível de serviço (fora o período usado para escolher o passo)
A = R.round(3)
A = A[~A.banco.str.startswith("anual 2008–2019")].pivot_table(index="regra", columns=["banco", "servico_alvo"], values="custo")
A = 100 * (A / A.min() - 1)
A["pior_caso"] = A.max(axis=1)
A = A.sort_values("pior_caso").round(2)
A.to_csv(f"{OUT}/n1_arrependimento.csv")
print(A.to_string())
