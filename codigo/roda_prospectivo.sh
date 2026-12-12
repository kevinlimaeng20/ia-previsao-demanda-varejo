#!/bin/bash
# Teste prospectivo congelado: todos os modelos nas origens de ago/2025 a ago/2026 (FM_ORIGENS=prospectivo), sobre o
# painel de 17/10/2026, com hiperparâmetros, membros e regras do estudo. Rode da raiz do repositório:
#   bash codigo/roda_prospectivo.sh
# Ambientes: venv (requirements.txt) e venv_moirai (requirements-moirai.txt). Tempo e memória de cada modelo vão para
# resultados/analise/r3_tempos.csv. Num computador de 2 núcleos, sem GPU: cerca de 1,5 hora.
set -e
cd "$(dirname "$0")/.."
PY=${PY:-venv/bin/python}; PYM=${PYM:-venv_moirai/bin/python}
export HF_HUB_DISABLE_XET=1 FM_ORIGENS=prospectivo PYTHONPATH=codigo:analise
M="$PY codigo/mede.py"
$M "Estatísticos (ingênuo, ETS, Theta, ARIMA)" $PY codigo/02_estatisticos.py
$M "Chronos-Bolt Small" $PY codigo/03_fundacionais.py "Chronos-Bolt small"
$M "Chronos-Bolt Base" $PY codigo/03_fundacionais.py "Chronos-Bolt base"
$M "TimesFM 2.5" $PY codigo/03_fundacionais.py "TimesFM 2.5"
$M "Moirai 2.0" $PYM codigo/03b_moirai.py
$PY -c "import pandas as pd,sys; d=pd.read_csv(sys.argv[1],parse_dates=['origem','data_alvo']); d.to_parquet(sys.argv[1].replace('.csv.gz','.parquet'),index=False)" previsoes/Moirai_20_small_prosp.csv.gz && rm previsoes/Moirai_20_small_prosp.csv.gz
$M "LightGBM" $PY codigo/04_lightgbm.py
$M "LightGBM + fatores" $PY codigo/11_lightgbm_x.py real
$M "LightGBM + fatores selecionados" $PY codigo/11_lightgbm_x.py selecionado
$M "Chronos-2" $PY codigo/12_chronos2.py uni
$M "Chronos-2 conjunto" $PY analise/f3_chronos2_ft.py cruzado
