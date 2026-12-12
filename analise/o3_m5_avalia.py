"""Teste 5 (avaliação): o que se mantém no nível de produto e loja (M5/Walmart, semanal, 1 a 4 semanas à frente)?
(a) Precisão: modelos e combinações, contra a média móvel de 8 semanas (reposição tradicional).
(b) Dados externos: LightGBM com e sem preço, eventos e SNAP; Chronos-2 com e sem previsão em conjunto.
(c) Decisão de estoque (serviço 80%, 90%, 95%): pedir a previsão; estoque de segurança clássico (z·σ);
    tradicional calibrado; faixa do Chronos-2; sistema + margem igual; sistema + margem pela incerteza; + margem adaptativa.
Custo do erro = serviço·falta + (1 − serviço)·sobra, em % da venda semanal média do item. Avaliação nas 26 últimas origens
(≈ 1 ano, mai/2015–mai/2016); as 12 primeiras só calibram as margens. IC por bootstrap dos itens.
Resultados por segmento: estabelecido (amostra original), intermitente, histórico curto, lançamento e loja-departamento.
As margens são calibradas com todos os itens-loja juntos (como faria um varejista), e o serviço é medido em cada segmento."""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm
from base import OUT
from sistema_util import compara

pd.set_option("display.width", 250)
T = pd.read_parquet(f"{OUT}/m5_semanal.parquet")
P = pd.concat([pd.read_parquet(f"{OUT}/m5_prev_{q}.parquet") for q in ("estat", "c2conj", "c2", "lgb", "lgbext")
               if os.path.exists(f"{OUT}/m5_prev_{q}.parquet")], ignore_index=True)
P["origem"] = pd.to_datetime(P.origem); P["ds"] = pd.to_datetime(P.ds)
ORIG = np.sort(P.origem.unique()); AVAL = ORIG[12:]
real = T.set_index(["unique_id", "ds"]).y
nivel = T.drop_duplicates("unique_id").set_index("unique_id").nivel
segm = T.drop_duplicates("unique_id").set_index("unique_id").segmento
SEGS = ["estabelecido", "intermitente", "histórico curto", "lançamento", "loja-departamento"]
# escala de avaliação (depois do fato): venda semanal média de cada série no ano avaliado
esc = T[(T.ds > AVAL[0]) & (T.ds <= T.ds.max())].groupby("unique_id").y.mean().clip(lower=0.1)
K = ["unique_id", "origem", "h", "ds"]
W = P.pivot_table(index=K, columns="modelo", values="q50").reset_index()
c2q = P[P.modelo == "Chronos-2 conjunto"].set_index(K)[["q10", "q20", "q30", "q40", "q50", "q60", "q70", "q80", "q90", "q95"]]
W = W.join(c2q.add_prefix("c2_"), on=K)
W["y"] = real.reindex(pd.MultiIndex.from_frame(W[["unique_id", "ds"]])).values
W = W.dropna(subset=["y"]).reset_index(drop=True)
W["nivel"] = W.unique_id.map(nivel); W["segmento"] = W.unique_id.map(segm); W["escala"] = W.unique_id.map(esc)
if "Chronos-2" not in W:
    W["Chronos-2"] = np.nan
# estoque de segurança clássico: desvio-padrão da venda semanal nas 52 semanas até a origem
Tg = T.sort_values(["unique_id", "ds"]).copy(); gg = Tg.groupby("unique_id").y
Tg["sd52"] = gg.transform(lambda v: v.rolling(52, min_periods=8).std())
Tg["media52"] = gg.transform(lambda v: v.rolling(52, min_periods=8).mean()).clip(lower=0.1)   # unidade conhecida na data da decisão
W = W.merge(Tg[["unique_id", "ds", "sd52", "media52"]].rename(columns={"ds": "origem"}), on=["unique_id", "origem"], how="left")
INTER = ["ETS", "Croston", "ADIDA", "IMAPA", "TSB"]
W["Estatísticos (mediana)"] = W[INTER].median(axis=1)
W["Sistema"] = W[INTER + ["Chronos-2 conjunto", "LightGBM"]].median(axis=1)
W["Sistema com preço e eventos"] = W[INTER + ["Chronos-2 conjunto", "LightGBM + preço e eventos"]].median(axis=1)
W["Chronos-2 conjunto + LightGBM + ETS"] = W[["Chronos-2 conjunto", "LightGBM", "ETS"]].median(axis=1)
W["Chronos-2 conjunto + LightGBM com preço + ETS"] = W[["Chronos-2 conjunto", "LightGBM + preço e eventos", "ETS"]].median(axis=1)
MODS = ["Média móvel 8 sem.", "Ingênuo sazonal", "ETS", "Croston", "ADIDA", "IMAPA", "TSB", "Estatísticos (mediana)", "Chronos-2", "Chronos-2 conjunto",
        "LightGBM", "LightGBM + preço e eventos", "Chronos-2 conjunto + LightGBM + ETS", "Chronos-2 conjunto + LightGBM com preço + ETS", "Sistema", "Sistema com preço e eventos"]
A = W[W.origem.isin(AVAL)].reset_index(drop=True)


def mae_serie(x, col):
    return (np.abs(x[col] - x.y) / x.escala).groupby(x.unique_id).mean()


def razao(x, a, b):
    x = x.dropna(subset=[a, b])                                  # o ingênuo sazonal não existe antes de 52 semanas
    if x.empty:
        return np.nan, np.nan, np.nan, np.nan
    ma, mb = mae_serie(x, a), mae_serie(x, b)
    lr = np.log((ma + 1e-3) / (mb + 1e-3)); rng = np.random.default_rng(2026); idx = rng.integers(0, len(lr), (1000, len(lr)))
    bs = np.exp(lr.values[idx].mean(1))
    return np.exp(lr.mean()), np.percentile(bs, 2.5), np.percentile(bs, 97.5), 100 * (ma < mb).mean()


lin = []
for nv, x in A.groupby("segmento"):
    for m in MODS:
        r, lo, hi, pm = razao(x, m, "Média móvel 8 sem.")
        lin.append(dict(nivel=nv, series=x.unique_id.nunique(), previsoes=int(x[m].notna().sum()), modelo=m, erro_medio_pct_da_venda=100 * (np.abs(x[m] - x.y) / x.escala).mean(),
                        erro_rel_media_movel=r, IC=f"{lo:.3f} a {hi:.3f}", pct_itens_melhor=pm, vies_pct=100 * (x[m] - x.y).sum() / x.y.sum()))
Pp = pd.DataFrame(lin); Pp.round(3).to_csv(f"{OUT}/m5_precisao.csv", index=False)
print(Pp.round(3).to_string(index=False))
lin = []
for nv, x in A.groupby("segmento"):
    for a, b in (("LightGBM + preço e eventos", "LightGBM"), ("Sistema com preço e eventos", "Sistema"), ("Chronos-2 conjunto", "Chronos-2"),
                 ("Chronos-2 conjunto + LightGBM com preço + ETS", "Chronos-2 conjunto + LightGBM + ETS"), ("Chronos-2 conjunto + LightGBM + ETS", "Chronos-2 conjunto"),
                 ("Sistema", "Estatísticos (mediana)"), ("Sistema", "Chronos-2 conjunto")):
        r, lo, hi, pm = razao(x, a, b)
        lin.append(dict(nivel=nv, comparacao=f"{a} × {b}", reducao_erro_pct=100 * (1 - r), IC=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}", pct_itens_melhor=pm))
Cp = pd.DataFrame(lin); Cp.round(2).to_csv(f"{OUT}/m5_comparacoes.csv", index=False); print(Cp.round(2).to_string(index=False))

# ---------------- (c) decisão
hb = (W.h.values >= 3).astype(int)                       # faixas de horizonte: 1–2 e 3–4 semanas
u_band = np.maximum(W.c2_q90 - W.c2_q10, 0.1 * W.media52).values


def calib(prev, unid, t, adapt=None):
    """Quantidade = prev + k·unid, k = quantil (nível t) dos erros já observados (y − prev)/unid, por faixa de horizonte.
    adapt = passo anual da margem adaptativa (ACI sobre o nível); None = margem estática."""
    s = (W.y.values - prev) / unid; k_usado = np.full(len(W), np.nan); g = (adapt or 0) / 26
    grupos = [(nv, b) for nv in ("item-loja", "loja-departamento") for b in (0, 1)]   # calibra cada nível e faixa à parte
    lev = {gr: t for gr in grupos}; gm = {gr: (W.nivel.values == gr[0]) & (hb == gr[1]) for gr in grupos}
    anterior = None
    for o in ORIG:
        if o >= ORIG[12] and adapt and anterior is not None:
            novo = ((W.ds > anterior) & (W.ds <= o)).values & ~np.isnan(k_usado)
            for gr in grupos:
                m = novo & gm[gr]
                if m.sum():
                    lev[gr] = np.clip(lev[gr] + g * ((s[m] > k_usado[m]).mean() - (1 - t)), 0.5, 0.995)
        if o >= ORIG[12]:
            tr = (W.ds <= o).values; te = (W.origem == o).values
            for gr in grupos:
                mt = te & gm[gr]; mb = tr & gm[gr]
                if mt.sum() and mb.sum():
                    k_usado[mt] = np.quantile(s[mb], lev[gr])
        anterior = o
    return np.clip(prev + k_usado * unid, 0, None)


res, cmp_ = [], []
for t in (0.8, 0.9, 0.95):
    z = norm.ppf(t); qc = f"c2_q{int(round(100 * t))}"
    sd = np.nan_to_num(W.sd52.values, nan=0.0)
    regras = {"pedir a previsão central (sistema)": W["Sistema"].values,
              "estoque de segurança clássico: média móvel + z·desvio": np.clip(W["Média móvel 8 sem."].values + z * sd, 0, None),
              "tradicional calibrado: média móvel + margem histórica": calib(W["Média móvel 8 sem."].values, W.media52.values, t),
              "faixa do Chronos-2 em conjunto": W[qc].values,
              "sistema + margem igual (proporcional à venda média)": calib(W["Sistema"].values, W.media52.values, t),
              "sistema + margem pela incerteza de cada item": calib(W["Sistema"].values, u_band, t),
              "sistema + margem adaptativa": calib(W["Sistema"].values, u_band, t, adapt=0.25),
              "sistema com preço e eventos + margem pela incerteza": calib(W["Sistema com preço e eventos"].values, u_band, t),
              "Chronos-2 conjunto + margem pela incerteza": calib(W["Chronos-2 conjunto"].values, u_band, t),
              "Chronos-2 conjunto + margem adaptativa": calib(W["Chronos-2 conjunto"].values, u_band, t, adapt=0.25),
              "3 modelos (Chronos-2, LightGBM com preço, ETS) + margem pela incerteza": calib(W["Chronos-2 conjunto + LightGBM com preço + ETS"].values, u_band, t),
              "3 modelos (Chronos-2, LightGBM com preço, ETS) + margem adaptativa": calib(W["Chronos-2 conjunto + LightGBM com preço + ETS"].values, u_band, t, adapt=0.25)}
    for nv in SEGS:
        rows = (W.origem.isin(AVAL) & (W.segmento == nv)).values; x = W[rows]
        if not rows.any():
            continue
        def custo(q):
            c = 100 * (t * np.clip(x.y.values - q[rows], 0, None) + (1 - t) * np.clip(q[rows] - x.y.values, 0, None)) / x.escala.values
            return pd.Series(c).groupby(x.unique_id.values).mean()
        base = custo(regras["estoque de segurança clássico: média móvel + z·desvio"]); base2 = custo(regras["tradicional calibrado: média móvel + margem histórica"])
        for nome, q in regras.items():
            c = custo(q); a, lo, hi, pm = compara(c, base); b, lo2, hi2, pm2 = compara(c, base2)
            cu = (t * np.clip(x.y.values - q[rows], 0, None) + (1 - t) * np.clip(q[rows] - x.y.values, 0, None)).sum() / x.y.values.sum() * 100
            res.append(dict(nivel=nv, servico_alvo=t, regra=nome, custo_pct_venda_media=c.mean(), custo_pct_volume=cu, servico=100 * (x.y.values <= q[rows]).mean(),
                            economia_vs_classico=100 * (1 - a), IC_vs_classico=f"{100 * (1 - hi):.1f} a {100 * (1 - lo):.1f}",
                            economia_vs_trad_calibrado=100 * (1 - b), IC_vs_trad_calibrado=f"{100 * (1 - hi2):.1f} a {100 * (1 - lo2):.1f}"))
R = pd.DataFrame(res); R.round(3).to_csv(f"{OUT}/m5_decisao.csv", index=False)
print(R.round(2).to_string(index=False))
