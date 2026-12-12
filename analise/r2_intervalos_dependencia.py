"""Intervalos de confiança que preservam dependência, comparados com a reamostragem simples de séries do estudo.

As 171 séries não são independentes: séries da mesma atividade (Brasil e estados) e da mesma UF (todas as atividades)
sofrem os mesmos choques, e origens vizinhas têm horizontes que se sobrepõem. O IC de 95% de cada comparação é refeito
com sete esquemas de reamostragem (1.000 réplicas cada):
  séries (o do estudo) | atividades (12 grupos) | UFs (28 grupos: Brasil e 27 UFs) | blocos móveis de origens
  (12 origens mensais no teste, 3 anos na simulação) | cada um dos três primeiros combinado com os blocos.
No esquema "séries (estudo)" os sorteios seguem os do estudo (boot_ic em a1_assertividade.py e compara em
sistema_util.py), de modo que essa linha reproduz os intervalos publicados.
Comparações: (a) precisão, razão entre os erros (MASE) de dois modelos, média geométrica entre as séries, nas 38
origens do teste (Tabela 3 e ganho dos fatores); (b) decisão de estoque a 90%, razão entre custos médios contra o
método tradicional, nas 26 origens avaliadas do teste (sistema completo e combinação pré-especificada de 8 modelos)
e na simulação ano a ano (alvos de 2008 a 2026, sem 2020-2021).
Uso: python analise/r2_intervalos_dependencia.py
Saídas: resultados/analise/r2_intervalos.csv (razão e IC por esquema) e r2_intervalos_resumo.csv."""
import numpy as np
import pandas as pd
from base import OUT, carrega_previsoes, meta, painel
from sistema_util import banco_teste, banco_anual, combina, prepara, margens

NB, SEED = 1000, 2026
P = painel(); M = meta(P)


def contagens(sorteios, n):
    return np.stack([np.bincount(s, minlength=n) for s in sorteios]).astype(float)


def pesos_grupos(ids, grupo, rng):
    """Vezes que cada série entra quando se sorteiam grupos inteiros, com reposição."""
    g = grupo.reindex(ids).values
    nomes = np.unique(g); gi = np.searchsorted(nomes, g)
    cont = contagens(rng.integers(0, len(nomes), (NB, len(nomes))), len(nomes))
    return cont[:, gi]


def pesos_blocos(n_orig, L, rng):
    """Bootstrap de blocos móveis: vezes que cada origem entra ao juntar blocos de L origens consecutivas."""
    k = int(np.ceil(n_orig / L)); out = np.zeros((NB, n_orig))
    for b in range(NB):
        ini = rng.integers(0, n_orig - L + 1, k)
        sel = np.concatenate([np.arange(i, i + L) for i in ini])[:n_orig]
        out[b] = np.bincount(sel, minlength=n_orig)
    return out


def esquemas(ids, n_orig, L, padrao):
    n = len(ids)
    if padrao == "boot_ic":    # a1_assertividade.py: uma chamada por réplica
        rng = np.random.default_rng(SEED); Ws = contagens([rng.integers(0, n, n) for _ in range(NB)], n)
    else:                      # sistema_util.compara: todas as réplicas numa chamada
        Ws = contagens(np.random.default_rng(SEED).integers(0, n, (NB, n)), n)
    Wa = pesos_grupos(ids, M.ativ, np.random.default_rng(SEED + 1))
    Wu = pesos_grupos(ids, M.geo, np.random.default_rng(SEED + 2))
    C = pesos_blocos(n_orig, L, np.random.default_rng(SEED + 3))
    um_s, um_o = np.ones((NB, n)), np.ones((NB, n_orig))
    return {"séries (estudo)": (Ws, um_o), "atividades": (Wa, um_o), "UFs": (Wu, um_o), f"blocos de {L} origens": (um_s, C),
            "séries + blocos": (Ws, C), "atividades + blocos": (Wa, C), "UFs + blocos": (Wu, C)}


lin = []

# ---------------------------------------------------------------- (a) precisão: soma do MASE nos horizontes, série × origem
d = carrega_previsoes(P)
pares = [("Combinação (todos)", "ARIMA"), ("LightGBM + fatores", "ARIMA"), ("Chronos-2", "ARIMA"), ("Moirai 2.0", "ARIMA"),
         ("Chronos-2", "LightGBM + fatores"), ("Combinação (todos)", "LightGBM + fatores"), ("LightGBM + fatores", "LightGBM")]
mods = sorted({m for p in pares for m in p})
X = d[d.modelo.isin(mods)].pivot_table(index=["unique_id", "origem"], columns="modelo", values="mase", aggfunc="sum")
ids = sorted(X.index.get_level_values(0).unique()); origs = sorted(X.index.get_level_values(1).unique())
cubo = {m: X[m].unstack("origem").reindex(index=ids, columns=origs).values for m in mods}
E = esquemas(ids, len(origs), 12, "boot_ic")
for a, b in pares:
    Sa, Sb = cubo[a], cubo[b]
    est = np.exp(np.mean(np.log(Sa.sum(1) / Sb.sum(1))))
    for nome, (W, C) in E.items():
        la = np.log((C @ Sa.T) / (C @ Sb.T))                      # réplicas × séries
        bs = np.exp((W * la).sum(1) / W.sum(1))
        lo, hi = np.percentile(bs, [2.5, 97.5])
        lin.append(dict(tipo="precisão, teste (38 origens)", comparacao=f"{a} × {b}", esquema=nome, razao=est, IC_inf=lo, IC_sup=hi))

# ---------------------------------------------------------------- (b) decisão a 90%: custo médio por série e origem
ORIG8 = ["ETS", "Moirai 2.0", "TimesFM 2.5", "Theta", "LightGBM", "Chronos-Bolt M", "ARIMA", "Chronos-Bolt P"]
CFG = {"teste": (banco_teste, 12, {"sistema completo (11 modelos)": ORIG8 + ["LightGBM + fatores", "LightGBM + fatores sel.", "Chronos-2 conjunto"],
                                   "combinação pré-especificada (8 modelos)": ORIG8}),
       "simulação": (banco_anual, 3, {"sistema da simulação (8 modelos)": ["ETS", "Theta", "ARIMA", "LightGBM", "Chronos-Bolt P", "Chronos-Bolt M",
                                                                          "TimesFM 2.5", "Chronos-2 conjunto"]})}
t = 0.9


def custo(X, q):
    return 100 * (t * np.clip(X.y.values - q, 0, None) + (1 - t) * np.clip(q - X.y.values, 0, None)) / X.y.values


def matriz(X, c, aval):
    """Soma do custo por série × origem (a contagem de meses vem de conta())."""
    return pd.Series(c[aval]).groupby([X.unique_id.values[aval], X.origem.values[aval]]).sum().unstack()


def conta(X, aval):
    return pd.Series(np.ones(aval.sum())).groupby([X.unique_id.values[aval], X.origem.values[aval]]).sum().unstack()


for banco_nome, (banco, L, sistemas) in CFG.items():
    D = banco()
    N = prepara(combina(D, ["Ingênuo sazonal"], "N")); origens = np.sort(N.origem.unique())
    Qn = margens(N, origens, "fixa")
    if banco_nome == "teste":
        rec = lambda X: X.origem.isin(origens[12:]).values
        rot = "26 origens"
    else:
        rec = lambda X: (X.data_alvo.dt.year.between(2008, 2026) & ~X.data_alvo.dt.year.isin([2020, 2021])).values
        rot = "alvos 2008–2026 sem 2020–21"
    trad = matriz(N, custo(N, Qn[t]), rec(N)); nt = conta(N, rec(N))
    for rotulo, membros in sistemas.items():
        S = prepara(combina(D, membros, "S")); Qc = margens(S, origens, "incerteza"); Qf = margens(S, origens, "fixa")
        av = rec(S)
        regras = {"margem pela incerteza": matriz(S, custo(S, Qc[t]), av), "quantil dos próprios modelos": matriz(S, custo(S, S.q90.values), av),
                  "margem igual": matriz(S, custo(S, Qf[t]), av), "previsão central": matriz(S, custo(S, S.prev.values), av)}
        ids2 = sorted(trad.index); og2 = sorted(trad.columns)
        E2 = esquemas(ids2, len(og2), L, "compara")
        Tb = trad.reindex(index=ids2, columns=og2).values
        ns = conta(S, av).reindex(index=ids2, columns=og2).values; nn = nt.reindex(index=ids2, columns=og2).values
        for nome_r, R in regras.items():
            Ra = R.reindex(index=ids2, columns=og2).values
            ok = ~np.isnan(Ra) & ~np.isnan(Tb)
            assert np.allclose(np.where(ok, ns, 0), np.where(ok, nn, 0))       # mesmos meses nas duas regras
            Ra0, Tb0, K = np.where(ok, Ra, 0), np.where(ok, Tb, 0), np.where(ok, ns, 0)
            est = np.mean(Ra0.sum(1) / K.sum(1)) / np.mean(Tb0.sum(1) / K.sum(1))   # média por série, como em compara()
            for nome, (W, C) in E2.items():
                ca = (C @ Ra0.T) / (C @ K.T); cb = (C @ Tb0.T) / (C @ K.T)      # réplicas × séries: média dos meses
                bs = (W * ca).sum(1) / (W * cb).sum(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                lin.append(dict(tipo=f"decisão 90%, {banco_nome} ({rot}), {rotulo}", comparacao=f"{nome_r} × tradicional", esquema=nome,
                                razao=est, IC_inf=lo, IC_sup=hi))

R = pd.DataFrame(lin)
R["esquema"] = R.esquema.str.replace(r"blocos de \d+ origens", "blocos de origens", regex=True)
R["largura"] = R.IC_sup - R.IC_inf
base_w = R[R.esquema == "séries (estudo)"].set_index(["tipo", "comparacao"]).largura
R["largura_rel_estudo"] = R.largura / base_w.reindex(list(zip(R.tipo, R.comparacao))).values
R["exclui_1"] = (R.IC_sup < 1) | (R.IC_inf > 1)
R.round(4).to_csv(f"{OUT}/r2_intervalos.csv", index=False)
ordem = ["séries (estudo)", "atividades", "UFs", "blocos de origens", "séries + blocos", "atividades + blocos", "UFs + blocos"]
S2 = (R.groupby("esquema").agg(largura_rel_mediana=("largura_rel_estudo", "median"), largura_rel_max=("largura_rel_estudo", "max"),
                               comparacoes_que_excluem_1=("exclui_1", "sum"), comparacoes=("exclui_1", "size")).reindex(ordem))
S2.round(3).to_csv(f"{OUT}/r2_intervalos_resumo.csv")
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print(S2.round(2).to_string())
print(R[R.esquema.isin(["séries (estudo)", "atividades + blocos", "UFs + blocos"])].round(3).to_string(index=False))
