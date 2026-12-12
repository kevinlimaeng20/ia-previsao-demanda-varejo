"""Sistema completo (preparação): Chronos-2 prevendo todas as séries de cada origem em conjunto (cross-learning),
nas origens da simulação ano a ano (dez/2004–dez/2025). Saída separada (anualx_*) para não alterar a avaliação b2."""
import os, time
import numpy as np
import pandas as pd
import torch
from base import OUT, painel, QCOLS
from comum import REVISOES  # commits fixos dos pesos

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from chronos import Chronos2Pipeline

H = 12; MIN_HIST = 36; QUANTIS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ORIGENS = pd.date_range("2004-12-01", "2025-12-01", freq="12MS")
torch.set_num_threads(2)
p = painel(); series = {u: g.set_index("data").valor for u, g in p.groupby("unique_id")}
pipe = Chronos2Pipeline.from_pretrained("amazon/chronos-2", device_map="cpu", revision=REVISOES["amazon/chronos-2"])
out = []; t0 = time.time()
for o in ORIGENS:
    us = [u for u, s in series.items() if len(s[:o]) >= MIN_HIST]
    ctx = [torch.tensor(series[u][:o].values, dtype=torch.float32) for u in us]
    q, _ = pipe.predict_quantiles(ctx, prediction_length=H, quantile_levels=QUANTIS, cross_learning=True, batch_size=256)
    for u, Q in zip(us, q):
        g = pd.DataFrame(np.sort(np.asarray(Q).reshape(-1, H, len(QUANTIS))[0], axis=1), columns=QCOLS)
        g["unique_id"] = u; g["origem"] = o; g["h"] = np.arange(1, H + 1)
        g["data_alvo"] = [o + pd.DateOffset(months=int(h)) for h in g.h]; g["modelo"] = "Chronos-2 conjunto"
        out.append(g)
    print(o.date(), len(us), f"{time.time() - t0:.0f}s", flush=True)
pd.concat(out, ignore_index=True).to_parquet(f"{OUT}/anualx_chronos2-conjunto.parquet", index=False)
print("ok")
