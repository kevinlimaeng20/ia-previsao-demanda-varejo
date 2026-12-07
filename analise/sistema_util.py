"""Peças do sistema completo de previsão e decisão, usadas por m1 (viés) e m2 (sistema de ponta a ponta).
Tudo é feito "sem olhar o futuro": em cada origem só entram erros de previsões cujo alvo já foi observado."""
import numpy as np
import pandas as pd
from base import OUT, painel, meta, QCOLS, boot_ic

K = ["unique_id", "origem", "h", "data_alvo"]
TAUS = [0.5, 0.7, 0.8, 0.9, 0.95]
NIVEIS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
_P = painel(); _M = meta(_P)
REAL = _P.set_index(["unique_id", "data"]).valor
ESC = {u: (g.set_index("data").valor - g.set_index("data").valor.shift(12)).abs().expanding().mean() for u, g in _P.groupby("unique_id")}


def _completa(d):
    d["origem"] = pd.to_datetime(d.origem); d["data_alvo"] = pd.to_datetime(d.data_alvo)
    d["y"] = REAL.reindex(list(zip(d.unique_id, d.data_alvo))).values
    d["escala"] = [ESC[u].get(o) for u, o in zip(d.unique_id, d.origem)]
    return d.dropna(subset=["y"])


def banco_teste():
    """Teste: 38 origens mensais (jul/2022–ago/2025), modelos do estudo + Chronos-2 conjunto."""
    d = pd.read_parquet(f"{OUT}/previsoes_teste.parquet")
    d = d[~d.modelo.str.startswith("Combinação")][K + ["modelo"] + QCOLS + ["y", "escala"]]
    c = pd.read_parquet(f"{OUT}/c2_cruzado.parquet")[K + ["modelo"] + QCOLS]
    c["origem"] = pd.to_datetime(c.origem); c["data_alvo"] = pd.to_datetime(c.data_alvo)
    c = c.merge(d.drop_duplicates(K)[K + ["y", "escala"]], on=K)
    return pd.concat([d, c], ignore_index=True)


def banco_anual():
    """Simulação ano a ano: origens em cada dezembro (2004–2025), 12 meses à frente."""
    arqs = ["anual_estatisticos", "anual_lightgbm", "anual_chronos-bolt-small", "anual_chronos-bolt-base", "anual_chronos2", "anual_timesfm", "anualx_chronos2-conjunto"]
    d = pd.concat([pd.read_parquet(f"{OUT}/{a}.parquet")[K + ["modelo"] + QCOLS] for a in arqs], ignore_index=True)
    d = _completa(d)
    n = d.modelo.nunique(); k = d.groupby(["unique_id", "origem"]).modelo.nunique()
    return d.merge(k[k == n].reset_index()[["unique_id", "origem"]], on=["unique_id", "origem"])


def combina(D, membros, nome):
    """Mediana, entre os modelos membros, de cada quantil (a previsão central é a mediana das medianas)."""
    x = D[D.modelo.isin(membros)]
    n = x.groupby(K).modelo.nunique()
    c = x.groupby(K)[QCOLS].median()[n == len(membros)].reset_index()
    c[QCOLS] = np.sort(c[QCOLS].values, axis=1)
    c = c.merge(D.drop_duplicates(K)[K + ["y", "escala"]], on=K)
    c["modelo"] = nome
    return c


def prepara(S):
    S = S.copy().reset_index(drop=True)
    S["prev"] = S.q50; S["larg"] = (S.q90 - S.q10) / S.q50; S["mes"] = S.data_alvo.dt.month
    S = S.join(_M[["ativ", "nivel"]], on="unique_id")
    return S


METODOS_VIES = ["nenhum", "global", "horizonte", "serie", "atividade", "mes", "serie+mes", "atividade+mes", "forma_mes"]
N0 = {"horizonte": 300, "serie": 60, "atividade": 300, "mes": 300}


def fator_vies(S, metodo, janela, origens, clip=0.25):
    """Fator multiplicativo (em log) aprendido com os erros dos alvos observados nos últimos `janela` meses."""
    r = np.log(S.y / S.prev).clip(-clip, clip)
    b = pd.Series(0.0, index=S.index)
    if metodo == "nenhum":
        return b
    COL = {"horizonte": "h", "serie": "unique_id", "atividade": "ativ", "mes": "mes"}
    for o in origens:
        tr = (S.data_alvo <= o) & (S.data_alvo > o - pd.DateOffset(months=janela))
        te = S.origem == o
        if tr.sum() == 0:
            continue
        rt = r[tr]; g = rt.mean(); x = S[te]
        if metodo == "global":
            v = np.full(te.sum(), g)
        elif metodo == "forma_mes":             # só a forma sazonal: desvio de cada mês do ano, sem mexer no nível
            st = rt.groupby(S.loc[tr, "mes"]).agg(["sum", "count"])
            v = (((st["sum"] + N0["mes"] * g) / (st["count"] + N0["mes"])) - g).reindex(x.mes).fillna(0).values
        else:                                   # cada parte: média encolhida para o viés geral; partes somam desvios
            v = np.zeros(te.sum())
            for i, parte in enumerate(metodo.split("+")):
                col = COL[parte]; st = rt.groupby(S.loc[tr, col]).agg(["sum", "count"])
                m = ((st["sum"] + N0[parte] * g) / (st["count"] + N0[parte])).reindex(x[col]).fillna(g).values
                v += m if i == 0 else (m - g)
        b[te] = v
    return b


def aplica_vies(S, b):
    S = S.copy(); f = np.exp(b.values)
    for c in QCOLS + ["prev"]:
        S[c] = S[c] * f
    return S


def margens(S, origens, metodo="incerteza"):
    """Quantis calibrados por horizonte (1–3, 4–7, 8–12) com os erros relativos já observados.
    metodo: 'incerteza' (proporcional à largura da faixa dos modelos), 'fixa' (igual para todas as séries)."""
    hb = np.digitize(S.h.values, [4, 8]); e = S.y / S.prev - 1
    out = {t: np.full(len(S), np.nan) for t in sorted(set(TAUS + NIVEIS))}
    for o in origens:
        tr = (S.data_alvo <= o).values; te = (S.origem == o).values
        for b in range(3):
            mb = tr & (hb == b); mb = mb if mb.sum() > 300 else tr; mt = te & (hb == b)
            if mb.sum() == 0 or mt.sum() == 0:
                continue
            for t in out:
                if metodo == "incerteza":
                    out[t][mt] = S.prev.values[mt] * (1 + np.quantile((e / S.larg).values[mb], t) * S.larg.values[mt])
                else:
                    out[t][mt] = S.prev.values[mt] * (1 + np.quantile(e.values[mb], t))
    return out


def avalia(S, Q, nome, ref_ingenuo=None):
    """Métricas de um sistema nas linhas de S. Q: dict nível -> quantidade/quantil (ou None para usar os quantis do próprio S)."""
    y = S.y.values; prev = S.prev.values
    ape = 100 * np.abs(prev - y) / y
    r = dict(sistema=nome, MAPE=ape.mean(), erro_mediano=np.median(ape), pct_acima=100 * (prev > y).mean(), vies_mediano_pct=np.median(100 * (prev - y) / y))
    mase = pd.Series(np.abs(prev - y) / S.escala.values).groupby(S.unique_id.values).mean()
    if ref_ingenuo is not None:
        r["MASE_rel_ingenuo"] = np.exp(np.log(mase / ref_ingenuo.reindex(mase.index)).mean())
    q = {t: (Q[t] if Q is not None else (S[f"q{int(round(100 * t))}"].values if f"q{int(round(100 * t))}" in S else np.full(len(S), np.nan))) for t in sorted(set(TAUS + NIVEIS))}
    if not np.isnan(q[0.1]).all():
        r["cobertura80"] = 100 * ((y >= q[0.1]) & (y <= q[0.9])).mean()
        r["perda_quantilica_pct"] = np.mean([100 * np.mean(np.maximum(t * (y - q[t]), (t - 1) * (y - q[t])) / y) for t in NIVEIS])
    for t in (0.8, 0.9, 0.95):
        if np.isnan(q[t]).all():
            continue
        c = 100 * (t * np.clip(y - q[t], 0, None) + (1 - t) * np.clip(q[t] - y, 0, None)) / y
        r[f"custo_{int(100 * t)}"] = c.mean(); r[f"servico_{int(100 * t)}"] = 100 * (y <= q[t]).mean()
    return r, mase


def custo_por_serie(S, q, t):
    y = S.y.values
    c = 100 * (t * np.clip(y - q, 0, None) + (1 - t) * np.clip(q - y, 0, None)) / y
    return pd.Series(c).groupby(S.unique_id.values).mean()


def compara(a, b, n=1000, seed=2026):
    """Razão a/b de médias por série, com IC por bootstrap das séries (a e b: Series por série)."""
    a, b = a.align(b, join="inner"); rng = np.random.default_rng(seed); idx = rng.integers(0, len(a), (n, len(a)))
    av, bv = a.values, b.values
    razao = av.mean() / bv.mean(); bs = av[idx].mean(1) / bv[idx].mean(1)
    return razao, np.percentile(bs, 2.5), np.percentile(bs, 97.5), 100 * (av < bv).mean()
