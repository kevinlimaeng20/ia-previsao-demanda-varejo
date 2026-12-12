"""Safra nova da PMC: alvos de setembro e outubro de 2026 e revisões em relação à safra usada no estudo.

O estudo usou a PMC extraída em 17/10/2026 (dados/painel_pmc.csv, até ago/2026), que fica intocada.
Este script baixa de novo as mesmas tabelas (8882 e 8880, variável 7169) numa pasta própria e:
  1. guarda os valores de set/2026 e out/2026 das 171 séries, alvos do teste prospectivo (nunca vistos no estudo);
  2. mede quanto os meses já existentes foram revisados entre as duas safras.

Uso: python analise/r1_safra_nova.py [--baixar]
  --baixar  baixa as tabelas para dados/safra_2026-12-11/ (sem a opção, usa os arquivos já salvos lá).
  3. mede a variação anual dos meses novos (contra o mesmo mês de 2025, na safra nova), que descreve o período do teste.
Saídas: dados/safra_2026-12-11/painel_pmc.csv; resultados/analise/r1_alvos_novos.csv,
        r1_revisoes_resumo.csv, r1_revisoes_por_defasagem.csv, r1_variacao_anual_novos.csv"""
import json, os, subprocess, sys
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAFRA = os.path.join(RAIZ, "dados", "safra_2026-12-11")
OUT = os.path.join(RAIZ, "resultados", "analise")
URL = "https://apisidra.ibge.gov.br/values/t/{t}/{n}/v/7169/p/all/c11046/56734{c}"
ARQ = {"pmc8882_br": URL.format(t=8882, n="n1/all", c="/c85/all"),
       "pmc8882_uf": URL.format(t=8882, n="n3/all", c="/c85/all"),
       "pmc8880": URL.format(t=8880, n="n1/all/n3/all", c="")}
FIM_ESTUDO = pd.Timestamp("2026-08-01")

os.makedirs(SAFRA, exist_ok=True)
if "--baixar" in sys.argv:
    for nome, u in ARQ.items():
        subprocess.run(["curl", "-s", "-m", "600", "-o", os.path.join(SAFRA, f"{nome}.json"), u], check=True)
        print("baixado:", nome)

linhas = []
for nome in ARQ:
    d = pd.DataFrame(json.load(open(os.path.join(SAFRA, f"{nome}.json")))[1:])
    x = pd.DataFrame({"geo": d.D1N, "geo_cod": d.D1C.astype(int), "periodo": d.D3C.astype(int),
                      "valor": pd.to_numeric(d.V, errors="coerce")})
    if "D5C" in d:
        x["ativ"], x["ativ_cod"] = d.D5N, d.D5C
    else:
        x["ativ"], x["ativ_cod"] = "Varejo total", "total"
    linhas.append(x)
novo = pd.concat(linhas, ignore_index=True).dropna(subset=["valor"])
novo["data"] = pd.to_datetime(novo.periodo.astype(str), format="%Y%m")
novo["serie"] = novo.geo + " | " + novo.ativ

velho = pd.read_csv(os.path.join(RAIZ, "dados", "painel_pmc.csv"), parse_dates=["data"])
series = sorted(velho.serie.unique())
novo = novo[novo.serie.isin(series)].sort_values(["geo_cod", "ativ_cod", "data"])
novo[["geo", "geo_cod", "ativ", "ativ_cod", "periodo", "valor", "data", "serie"]].to_csv(
    os.path.join(SAFRA, "painel_pmc.csv"), index=False)
ultimo = novo.data.max()
print(f"safra nova: {novo.serie.nunique()} das {len(series)} séries; último mês {ultimo.date()}")

# 1. alvos novos (depois do fim do painel do estudo)
alvos = novo[novo.data > FIM_ESTUDO][["serie", "data", "valor"]]
faltam = sorted(set(series) - set(alvos.serie))
assert not faltam, f"séries sem meses novos: {faltam[:5]}"
alvos.to_csv(os.path.join(OUT, "r1_alvos_novos.csv"), index=False)
print("alvos novos:", alvos.data.dt.strftime("%Y-%m").value_counts().sort_index().to_dict())

# 2. revisões dos meses que já estavam no painel do estudo
m = velho.merge(novo[["serie", "data", "valor"]], on=["serie", "data"], suffixes=("_17out", "_novo"))
assert len(m) == len(velho), "meses do estudo que sumiram da safra nova"
m["rev_pct"] = 100 * (m.valor_novo / m.valor_17out - 1)
m["revisado"] = m.rev_pct.abs() > 0.001
m["meses_antes_do_fim"] = (FIM_ESTUDO.year - m.data.dt.year) * 12 + (FIM_ESTUDO.month - m.data.dt.month)
m["nivel"] = np.where(m.serie.str.startswith("Brasil |"), "Brasil", "Estado")


def resumo(g):
    a = g.rev_pct.abs()
    return pd.Series({"pontos": len(g), "pct_revisados": 100 * g.revisado.mean(), "rev_abs_media_pct": a.mean(),
                      "rev_abs_p95_pct": a.quantile(0.95), "rev_abs_max_pct": a.max()})


recortes = {"todos os meses do painel (até ago/2026)": m,
            "alvos do teste (ago/2022 a ago/2026)": m[m.data >= "2022-08-01"],
            "últimos 12 meses do painel (set/2025 a ago/2026)": m[m.data >= "2025-09-01"],
            "últimos 3 meses do painel (jun a ago/2026)": m[m.data >= "2026-06-01"]}
R = pd.DataFrame({k: resumo(v) for k, v in recortes.items()}).T
for niv in ("Brasil", "Estado"):
    R.loc[f"últimos 12 meses, séries {'do Brasil' if niv == 'Brasil' else 'estaduais'}"] = resumo(
        m[(m.data >= "2025-09-01") & (m.nivel == niv)])
R.round(4).to_csv(os.path.join(OUT, "r1_revisoes_resumo.csv"))
D = m[m.meses_antes_do_fim <= 35].groupby("meses_antes_do_fim").apply(resumo, include_groups=False)
D.round(4).to_csv(os.path.join(OUT, "r1_revisoes_por_defasagem.csv"))
print(R.round(3).to_string())
print(D.head(6).round(3).to_string())

# 3. variação anual dos meses novos, contra o mesmo mês do ano anterior (ambos da safra nova)
V = []
for d in sorted(alvos.data.unique()):
    d = pd.Timestamp(d)
    a = novo[novo.data == d].set_index("serie").valor
    b = novo[novo.data == d - pd.DateOffset(years=1)].set_index("serie").valor
    v = 100 * (a / b.reindex(a.index) - 1)
    assert v.notna().all()
    V.append({"mes": d.strftime("%Y-%m"), "series": len(v), "variacao_mediana_pct": v.median(), "variacao_media_pct": v.mean(),
              "p25_pct": v.quantile(0.25), "p75_pct": v.quantile(0.75), "pct_series_em_queda": 100 * (v < 0).mean()})
V = pd.DataFrame(V); V.round(4).to_csv(os.path.join(OUT, "r1_variacao_anual_novos.csv"), index=False)
print(V.round(2).to_string(index=False))
