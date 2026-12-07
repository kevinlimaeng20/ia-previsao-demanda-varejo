"""Passo 1: junta as previsões do período de teste da parte 1 (modelos e fatores externos) (171 séries, 38 origens de
jul/2022 a ago/2025, 1 a 12 meses à frente, 9 quantis), monta as combinações e calcula os erros.
Gera resultados/analise/previsoes_teste.parquet, a base de a1, c1, e1, f1, f2, f3b, h1, j1, l1 e sistema_util."""
from base import OUT, carrega_previsoes

d = carrega_previsoes()
d.to_parquet(f"{OUT}/previsoes_teste.parquet", index=False)
print("previsões de teste:", len(d), "linhas,", d.modelo.nunique(), "modelos,", d.unique_id.nunique(), "séries")
