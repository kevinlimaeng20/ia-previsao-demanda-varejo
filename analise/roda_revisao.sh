#!/bin/bash
# Análises da revisão do artigo (dezembro de 2026), depois de codigo/roda_prospectivo.sh. Rode da raiz do repositório:
#   bash analise/roda_revisao.sh [m5]
# 1) refaz os intermediários .parquet que não vêm no repositório e confere a reprodução (os CSV versionados não
#    devem mudar: confira com git diff); 2) intervalos com dependência, teste prospectivo, prazo de entrega e
#    requisitos práticos; 3) com o argumento m5, a validação por produto ampliada (cerca de 1,5 hora em 2 núcleos, sem GPU).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-venv/bin/python}
export HF_HUB_DISABLE_XET=1 PYTHONPATH=codigo:analise
if [ "$1" != "m5" ]; then
  $PY analise/a0_previsoes_teste.py
  $PY analise/f3_chronos2_ft.py cruzado
  for m in estatisticos lightgbm chronos-bolt-small chronos-bolt-base timesfm chronos2; do $PY analise/b1_simulacao_anual.py $m; done
  $PY analise/m0_c2_conjunto_anual.py
  $PY analise/b2_avalia_anual.py
  $PY analise/m4_resumo_decisao.py
  $PY analise/r2_intervalos_dependencia.py
  $PY analise/r3_teste_prospectivo.py
  $PY analise/r4_prazo_entrega.py
  $PY analise/r5_requisitos.py
else
  $PY analise/o1_m5_prepara.py dados/m5
  for q in estat c2conj lgb lgbext; do $PY analise/o2_m5_modelos.py $q; done
  # Chronos-2 série a série só na amostra original e nos agregados (não depende das outras séries; poupa meia hora)
  M5_SEGMENTOS=estabelecido,loja-departamento $PY analise/o2_m5_modelos.py c2
  $PY analise/o3_m5_avalia.py
fi
