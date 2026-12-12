"""Teste 5 (previsões): 38 origens a cada 2 semanas (as 12 primeiras calibram, as 26 últimas ≈ 1 ano avaliam), 1 a 4
semanas à frente, 1.500 itens-loja da amostra original + 3.000 dos segmentos novos (intermitentes, histórico curto e
lançamentos) + 70 loja-departamento do M5. Uma série entra numa origem quando tem 13 semanas de histórico.
M5_SEGMENTOS (opcional) restringe as séries, por exemplo M5_SEGMENTOS=estabelecido,loja-departamento.
Uso: python analise/o2_m5_modelos.py estat | c2 | c2conj | lgb | lgbext
  estat  — ingênuo sazonal (52), média móvel de 8 semanas, ETS, Croston, ADIDA, IMAPA, TSB (statsforecast);
  c2     — Chronos-2 série a série;  c2conj — Chronos-2 prevendo as séries em conjunto (cross-learning);
  lgb    — LightGBM global só com o histórico e o calendário;  lgbext — + preço, eventos e SNAP (vale-alimentação)."""
import os, sys, time
import numpy as np
import pandas as pd
from base import OUT
from comum import REVISOES

QUAL = sys.argv[1]; H = 4; MIN_HIST = 13
T = pd.read_parquet(f"{OUT}/m5_semanal.parquet")
if os.environ.get("M5_SEGMENTOS"):
    T = T[T.segmento.isin(os.environ["M5_SEGMENTOS"].split(","))]
SUF = "_" + os.environ["M5_SUFIXO"] if os.environ.get("M5_SUFIXO") else ""


def elegiveis(o):   # séries com ao menos MIN_HIST semanas de histórico na origem
    return T.loc[(T.ds == o) & (T.n_hist >= MIN_HIST), "unique_id"].values
SEM = np.sort(T.ds.unique()); ORIG = SEM[np.arange(len(SEM) - 1 - H - 2 * 37, len(SEM) - H, 2)]
QL = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]; QC = [f"q{int(round(100 * q))}" for q in QL]
t0 = time.time(); out = []
print("origens:", pd.Timestamp(ORIG[0]).date(), "a", pd.Timestamp(ORIG[-1]).date(), len(ORIG), flush=True)
if QUAL == "estat":
    from statsforecast import StatsForecast
    from statsforecast.models import SeasonalNaive, WindowAverage, AutoETS, CrostonOptimized, ADIDA, IMAPA, TSB
    mods = [SeasonalNaive(52), WindowAverage(8), AutoETS(season_length=1), CrostonOptimized(), ADIDA(), IMAPA(), TSB(alpha_d=0.2, alpha_p=0.2)]
    nomes = {"SeasonalNaive": "Ingênuo sazonal", "WindowAverage": "Média móvel 8 sem.", "AutoETS": "ETS", "CrostonOptimized": "Croston",
             "ADIDA": "ADIDA", "IMAPA": "IMAPA", "TSB": "TSB"}
    for o in ORIG:
        tr = T[(T.ds <= o) & T.unique_id.isin(elegiveis(o))][["unique_id", "ds", "y"]]; tr["y"] = tr.y.astype(float)
        f = StatsForecast(models=mods, freq="7D", n_jobs=2).forecast(df=tr, h=H)
        f["h"] = f.groupby("unique_id").cumcount() + 1
        for k, nome in nomes.items():
            g = f[["unique_id", "ds", "h"]].copy(); g["q50"] = f[k].clip(lower=0).values; g["modelo"] = nome; g["origem"] = o; out.append(g)
        print(pd.Timestamp(o).date(), f"{time.time() - t0:.0f}s", flush=True)
elif QUAL in ("c2", "c2conj"):
    import torch
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    from chronos import Chronos2Pipeline
    torch.set_num_threads(2)
    pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", revision=REVISOES["amazon/chronos-2"])
    nome = "Chronos-2 conjunto" if QUAL == "c2conj" else "Chronos-2"
    rng = np.random.default_rng(0)
    for o in (ORIG if QUAL == "c2conj" else ORIG[12:]):          # série a série: só as origens avaliadas (comparação de precisão)
        tr = T[(T.ds <= o) & T.unique_id.isin(elegiveis(o))]
        us = tr.unique_id.unique()
        if QUAL == "c2conj":                                   # grupos: itens-loja da mesma loja juntos; agregados juntos
            us = np.array(sorted(us, key=lambda u: (u.split("__")[1], u)))
        grupos = tr.groupby("unique_id").y
        ctx = [torch.tensor(grupos.get_group(u).values[-512:], dtype=torch.float32) for u in us]
        kw = dict(cross_learning=True, batch_size=150) if QUAL == "c2conj" else dict(batch_size=256)
        q, _ = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=QL, **kw)
        ult = tr.groupby("unique_id").ds.max()
        for u, Q in zip(us, q):
            Q = np.sort(np.clip(np.asarray(Q).reshape(-1, H, len(QL))[0], 0, None), axis=1)
            g = pd.DataFrame(Q, columns=QC); g["unique_id"] = u; g["h"] = np.arange(1, H + 1)
            g["ds"] = [ult[u] + pd.Timedelta(weeks=int(h)) for h in g.h]; g["modelo"] = nome; g["origem"] = o; out.append(g)
        print(pd.Timestamp(o).date(), f"{time.time() - t0:.0f}s", flush=True)
else:
    import lightgbm as lgb
    EXT = QUAL == "lgbext"
    T = T.sort_values(["unique_id", "ds"]).reset_index(drop=True)
    T["semana_ano"] = pd.DatetimeIndex(T.ds).isocalendar().week.values.astype(int)
    for c in ("dept_id", "cat_id", "store_id", "state_id", "nivel"):
        T[c + "_c"] = T[c].astype("category").cat.codes
    g = T.groupby("unique_id")
    T["nivelm"] = g.y.transform(lambda v: v.shift(0).rolling(52, min_periods=8).mean()) + 0.1
    for k in range(8):
        T[f"lag{k}"] = g.y.shift(k) / T.nivelm
    for w in (4, 8, 13, 26):
        T[f"media{w}"] = g.y.transform(lambda v: v.rolling(w, min_periods=1).mean()) / T.nivelm
    T["zeros26"] = g.y.transform(lambda v: (v == 0).astype(float).rolling(26, min_periods=1).mean())
    T["preco_med52"] = g.sell_price.transform(lambda v: v.rolling(52, min_periods=1).mean())
    base_cols = [f"lag{k}" for k in range(8)] + [f"media{w}" for w in (4, 8, 13, 26)] + ["zeros26", "dept_id_c", "cat_id_c", "store_id_c", "state_id_c", "nivel_c"]
    ev_cols = ["sport", "cultural", "national", "religious", "snap"]
    linhas = []
    for h in range(1, H + 1):                                  # uma linha por (série, origem t, h); alvo e calendário em t+h
        L = T[["unique_id", "ds", "n_hist", "nivelm", "sell_price", "preco_med52"] + base_cols].copy()
        fut = g[["y", "semana_ano", "sell_price"] + ev_cols].shift(-h)
        L["h"] = h; L["alvo"] = fut.y / L.nivelm; L["y_alvo"] = fut.y; L["semana_alvo"] = fut.semana_ano
        L["ds_alvo"] = L.ds + pd.Timedelta(weeks=h)
        L["ano_ant"] = g.y.shift(52 - h) / L.nivelm             # mesma semana do ano anterior ao alvo
        if EXT:
            L["preco_rel_origem"] = fut.sell_price / L.sell_price; L["preco_rel_media"] = fut.sell_price / L.preco_med52
            for c in ev_cols:
                L[c + "_alvo"] = fut[c]
        linhas.append(L)
    X = pd.concat(linhas, ignore_index=True)
    FE = base_cols + ["h", "semana_alvo", "ano_ant"] + (["preco_rel_origem", "preco_rel_media"] + [c + "_alvo" for c in ev_cols] if EXT else [])
    par = dict(objective="tweedie", tweedie_variance_power=1.2, n_estimators=600, learning_rate=0.03, num_leaves=63, min_child_samples=100,
               subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=2, random_state=42)
    refits = ORIG[::6]
    for i, R in enumerate(refits):
        fim = refits[i + 1] if i + 1 < len(refits) else ORIG[-1] + np.timedelta64(1, "D")
        tr = X[(X.ds_alvo <= R) & X.alvo.notna() & (X.ds >= SEM[60])]
        m = lgb.LGBMRegressor(**par).fit(tr[FE], tr.alvo, categorical_feature=["dept_id_c", "cat_id_c", "store_id_c", "state_id_c", "nivel_c"])
        te = X[X.ds.isin([o for o in ORIG if R <= o < fim]) & (X.n_hist >= MIN_HIST)].copy()
        te["q50"] = np.clip(m.predict(te[FE]), 0, None) * te.nivelm
        te["modelo"] = "LightGBM + preço e eventos" if EXT else "LightGBM"
        out.append(te[["unique_id", "ds", "h", "q50", "modelo"]].assign(origem=te.ds.values, ds=te.ds_alvo.values))
        if i == len(refits) - 1:
            imp = pd.Series(m.booster_.feature_importance("gain"), FE); (100 * imp / imp.sum()).sort_values(ascending=False).round(2).to_csv(f"{OUT}/m5_importancia_{QUAL}{SUF}.csv")
        print(pd.Timestamp(R).date(), len(tr), f"{time.time() - t0:.0f}s", flush=True)
D = pd.concat(out, ignore_index=True)
D.to_parquet(f"{OUT}/m5_prev_{QUAL}{SUF}.parquet", index=False); print("ok", QUAL, len(D), f"{time.time() - t0:.0f}s")
