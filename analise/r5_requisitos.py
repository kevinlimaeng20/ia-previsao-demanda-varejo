"""Requisitos práticos por família de modelos e ficha dos pesos pré-treinados.

Tempo e memória vêm da execução do teste prospectivo (13 origens mensais, 171 séries, 2 núcleos sem GPU;
resultados/analise/r3_tempos.csv, gravado por codigo/mede.py). O custo de nuvem usa o preço público sob demanda do
AWS Fargate (Linux/x86, Leste dos EUA): US$ 0,000011244 por vCPU-segundo e US$ 0,000001235 por GB-segundo
(consulta em 11/12/2026), aplicado ao tempo de CPU e à memória máxima de cada modelo. As licenças vêm dos metadados dos
pacotes instalados e, para os pesos, do Hugging Face, assim como o commit, a data de criação e a da última alteração de
cada repositório de pesos.
Uso: python analise/r5_requisitos.py
Saídas: resultados/analise/r5_requisitos.csv e r5_pesos.csv"""
import importlib.metadata as md
import numpy as np
import pandas as pd
from base import OUT
from comum import REVISOES

N_ORIG, N_SERIES = 13, 171
CPU_S, GB_S = 0.000011244, 0.000001235
t = pd.read_csv(f"{OUT}/r3_tempos.csv").drop_duplicates("rotulo", keep="last").set_index("rotulo")
assert (t.codigo_saida == 0).all()

FICHA = {  # dados exigidos, licença (pacote ou pesos), implantação
    "Estatísticos (ingênuo, ETS, Theta, ARIMA)": ("histórico de cada série", "statsforecast", "pip; CPU; um ajuste por série e origem"),
    "LightGBM": ("histórico de todas as séries", "lightgbm", "pip; CPU; busca de hiperparâmetros uma vez e reajuste anual"),
    "LightGBM + fatores": ("histórico + 29 fatores externos com data de divulgação", "lightgbm",
                           "pip; CPU; exige coleta mensal dos fatores e controle das defasagens de divulgação"),
    "LightGBM + fatores selecionados": ("histórico + fatores de economia, clima e calendário", "lightgbm", "como o anterior, com menos fontes"),
    "Chronos-Bolt Small": ("histórico de cada série", "amazon/chronos-bolt-small", "pip; CPU; download dos pesos; sem treino"),
    "Chronos-Bolt Base": ("histórico de cada série", "amazon/chronos-bolt-base", "pip; CPU; download dos pesos; sem treino"),
    "TimesFM 2.5": ("histórico de cada série", "google/timesfm-2.5-200m-pytorch", "pip; CPU; download dos pesos; sem treino"),
    "Moirai 2.0": ("histórico de cada série", "Salesforce/moirai-2.0-R-small",
                   "ambiente Python 3.11 separado (uni2ts exige numpy < 2); uso só não comercial"),
    "Chronos-2": ("histórico de cada série", "amazon/chronos-2", "pip; CPU; download dos pesos; sem treino"),
    "Chronos-2 conjunto": ("histórico de todas as séries, previstas juntas", "amazon/chronos-2", "pip; CPU; todas as séries numa chamada"),
}

# ---------------------------------------------------------------- pesos: commit, datas e licença no Hugging Face
from huggingface_hub import HfApi
api = HfApi(); pesos = []
for repo, rev in REVISOES.items():
    i = api.model_info(repo, revision=rev)
    lic = (i.card_data or {}).get("license") if i.card_data else None
    pesos.append(dict(repositorio=repo, commit=i.sha, criado=str(i.created_at.date()), ultima_alteracao=str(i.last_modified.date()) if i.last_modified else "",
                      licenca=lic, igual_ao_usado=i.sha == rev))
W = pd.DataFrame(pesos); W.to_csv(f"{OUT}/r5_pesos.csv", index=False)
print(W.to_string(index=False))
LIC = dict(zip(W.repositorio, W.licenca))


def licenca(fonte):
    if "/" in fonte:
        return LIC.get(fonte, "?")
    m = md.metadata(fonte)
    return m.get("License-Expression") or m.get("License") or "?"


lin = []
for rot, (dados, fonte, impl) in FICHA.items():
    if rot not in t.index:
        continue
    r = t.loc[rot]
    cpu = r.cpu_segundos / N_ORIG; par = r.segundos / N_ORIG; gb = r.memoria_max_mb / 1024
    custo = cpu * CPU_S + gb * par * GB_S
    lin.append(dict(modelo=rot, dados_exigidos=dados, licenca=licenca(fonte), implantacao=impl,
                    tempo_por_origem_s=par, cpu_por_origem_s=cpu, memoria_max_gb=gb,
                    custo_por_origem_usd=custo, custo_100mil_series_usd=custo * 100000 / N_SERIES))
R = pd.DataFrame(lin); R.to_csv(f"{OUT}/r5_requisitos.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 50)
print(R.round(4).to_string(index=False))
