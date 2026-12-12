"""Decisão de estoque com prazo de entrega (simulação estilizada, apêndice do artigo).

Revisão mensal com prazo de entrega de L meses (L = 0, 1 e 2), estoque inicial, pedidos em trânsito e vendas pendentes
(a falta vira pedido pendente, atendido quando a mercadoria chega). No início de cada mês: (1) revisão: o pedido leva a
posição de estoque (estoque líquido + pedidos em trânsito) ao nível de reposição S; (2) chega o pedido feito L meses
antes; (3) ocorre a demanda do mês; (4) custo do mês = h·estoque positivo + b·pendente, com b = 9h (serviço-alvo 90%).
O pedido feito na revisão só chega L meses depois, e o seguinte vem no mês seguinte: S cobre a demanda dos L + 1 meses
que começam na revisão (horizontes 1 a L + 1 da origem). L = 0 é o caso de período único do artigo, agora com sobras e
pendências que passam de um mês para o outro.
S é montado a partir dos quantis de 90% de cada mês, das regras do artigo, de três formas:
  dependência total: soma dos quantis de 90% dos L + 1 meses (erros dos meses andam juntos);
  sem dependência: soma das previsões centrais + raiz da soma dos quadrados das margens (erros independentes);
  margem calibrada na soma: margem tirada dos erros passados da própria soma dos L + 1 meses, já observados na data da
    revisão, o que mede a dependência real (proporcional à incerteza no sistema; igual para todas as séries nas outras).
Teste: revisões nas 26 origens avaliadas (jul/2023 a ago/2025), demanda de ago/2023 a set/2025 (painel de 17/10/2026).
Na primeira revisão a posição de estoque começa no nível S da própria regra (pedidos em trânsito iguais à previsão
central dos L primeiros meses); os L primeiros meses ficam fora do custo. Custo em % das vendas do período, média por série.
Uso: python analise/r4_prazo_entrega.py
Saída: resultados/analise/r4_prazo_entrega.csv"""
import numpy as np
import pandas as pd
from base import OUT, meta, painel
from sistema_util import banco_teste, combina, prepara, margens, compara

T, HC, BC = 0.9, 0.1, 0.9                                      # serviço-alvo, custo de sobra e de falta por unidade
P = painel(); ATIV = meta(P).ativ
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
SIST = ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"]
D = banco_teste()
origens = pd.DatetimeIndex(np.sort(D.origem.unique())); REV = origens[12:]
Y = P.pivot(index="unique_id", columns="data", values="valor")
ids = sorted(D.unique_id.unique())


def base(nome, membros, metodo):
    """Previsão central e quantil de 90% de cada mês, por série × origem × horizonte (arrays [série, origem, h])."""
    S = prepara(combina(D, membros, nome))
    q = S.q90.values if metodo == "quantil" else margens(S, origens, metodo)[T]
    S = S.assign(qt=q)
    prev = S.pivot_table(index="unique_id", columns=["origem", "h"], values="prev").reindex(index=ids)
    qt = S.pivot_table(index="unique_id", columns=["origem", "h"], values="qt").reindex(index=ids)
    lg = S.pivot_table(index="unique_id", columns=["origem", "h"], values="larg").reindex(index=ids)
    forma = (len(ids), len(origens), 12)
    f = lambda X: X.reindex(columns=pd.MultiIndex.from_product([origens, range(1, 13)])).values.reshape(forma)
    return f(prev), f(qt), f(lg)


REGRAS = {"tradicional: ingênuo sazonal + margem histórica": (["Ingênuo sazonal"], "fixa"),
          "baseline operacional: ETS + margem dos próprios erros": (["ETS"], "fixa"),
          "pré-especificado: combinação dos 8, no próprio quantil": (ORIG8, "quantil"),
          "combinação dos 8 + margem pela incerteza": (ORIG8, "incerteza"),
          "sistema completo + margem pela incerteza": (SIST, "incerteza")}
BASES = {r: base(r[:20], m, met) for r, (m, met) in REGRAS.items()}
iR = np.searchsorted(origens, REV)


def soma_real(o_idx, L):
    """Demanda dos meses o+1 .. o+L+1 (série × origem)."""
    cols = [[origens[i] + pd.DateOffset(months=h) for h in range(1, L + 2)] for i in o_idx]
    return np.stack([Y.reindex(index=ids, columns=c).values.sum(1) for c in cols], axis=1)


def niveis(regra, L):
    prev, qt, lg = BASES[regra]
    p = prev[:, :, :L + 1]; q = qt[:, :, :L + 1]; m = q - p
    total = q.sum(2)                                                      # dependência total
    indep = p.sum(2) + np.sign(m.sum(2)) * np.sqrt((m ** 2).sum(2))       # sem dependência
    # margem calibrada na soma: erros relativos da soma já observados em cada revisão
    sp = p.sum(2); sl = (lg[:, :, :L + 1] * p).sum(2) / sp                # largura relativa da soma
    sy = soma_real(range(len(origens)), L)
    e = sy / sp - 1
    fim = np.array([origens[i] + pd.DateOffset(months=L + 1) for i in range(len(origens))])   # último mês de cada soma
    calib = np.full_like(sp, np.nan)
    prop = REGRAS[regra][1] == "incerteza"
    for i in iR:
        obs = np.flatnonzero(fim <= origens[i])
        if len(obs) == 0:
            continue
        if prop:
            k = np.nanquantile((e[:, obs] / sl[:, obs]).ravel(), T); calib[:, i] = sp[:, i] * (1 + k * sl[:, i])
        else:
            k = np.nanquantile(e[:, obs].ravel(), T); calib[:, i] = sp[:, i] * (1 + k)
    out = {"dependência total (soma dos quantis)": total, "sem dependência (raiz da soma dos quadrados)": indep}
    if REGRAS[regra][1] != "quantil":
        out["margem calibrada na soma"] = calib
    return {k: v[:, iR] for k, v in out.items()}, p[:, iR, :]


def simula(S, prev, L):
    """S: níveis de reposição [série, revisão]; prev: previsão central [série, revisão, h] (para os pedidos em trânsito iniciais)."""
    n, R = S.shape
    meses = [REV[k] + pd.DateOffset(months=1) for k in range(R)]          # mês que começa em cada revisão
    dem = Y.reindex(index=ids, columns=meses).values
    chega = np.zeros((n, R + L + 1))
    chega[:, :L] = prev[:, 0, :L]                                         # pedidos em trânsito na primeira revisão
    liq = S[:, 0] - chega[:, :L].sum(1)                                   # posição inicial = S
    custo = np.zeros((n, R)); falta = np.zeros((n, R)); estoque = np.zeros((n, R))
    for k in range(R):
        pos = liq + chega[:, k:k + L].sum(1) if L else liq.copy()
        chega[:, k + L] += np.maximum(S[:, k] - pos, 0)                   # pedido da revisão k chega em k + L
        liq = liq + chega[:, k] - dem[:, k]
        custo[:, k] = HC * np.maximum(liq, 0) + BC * np.maximum(-liq, 0)
        falta[:, k] = liq < 0; estoque[:, k] = np.maximum(liq, 0)
    v = slice(L, R)                                                       # sem os L primeiros meses
    return (pd.Series(100 * custo[:, v].sum(1) / dem[:, v].sum(1), index=ids),
            100 * (1 - falta[:, v].mean()), (estoque[:, v].sum(1) / dem[:, v].sum(1)).mean())


def ic_atividades(a, b, n=1000, seed=2026):
    rng = np.random.default_rng(seed); g = ATIV.reindex(a.index).values; nomes = np.unique(g)
    idx = {k: np.flatnonzero(g == k) for k in nomes}; bs = []
    for _ in range(n):
        ii = np.concatenate([idx[k] for k in rng.choice(nomes, len(nomes))]); bs.append(a.values[ii].mean() / b.values[ii].mean())
    return np.percentile(bs, [2.5, 97.5])


lin = []
TRAD = list(REGRAS)[0]
for L in (0, 1, 2):
    res = {}
    for regra in REGRAS:
        Ss, prev = niveis(regra, L)
        for forma, S in Ss.items():
            res[(regra, forma)] = simula(S, prev, L)
    for (regra, forma), (c, serv, est) in res.items():
        ref = res[(TRAD, forma)][0]
        a, lo, hi, _ = compara(c, ref); lo2, hi2 = ic_atividades(c, ref)
        lin.append(dict(prazo_meses=L, protecao_meses=L + 1, regra=regra, soma=forma, custo_pct_vendas=c.mean(), meses_sem_falta=serv,
                        estoque_medio_meses_de_venda=est, economia_vs_tradicional=100 * (1 - a),
                        IC_series=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}", IC_atividades=f"{100 * (1 - hi2):.1f} a {100 * (1 - lo2):.1f}"))
R = pd.DataFrame(lin)
R.to_csv(f"{OUT}/r4_prazo_entrega.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(R.round(2).to_string(index=False))
