# Como reproduzir

Todos os comandos rodam a partir da pasta raiz do repositório. Os tempos foram medidos num computador de 2 núcleos, sem placa de vídeo.

## 1. Ambientes

```bash
python3.13 -m venv venv && venv/bin/pip install -r requirements.txt
python3.11 -m venv venv_moirai && venv_moirai/bin/pip install -r requirements-moirai.txt   # só para o Moirai 2.0
```

Os pesos dos modelos pré-treinados são baixados do Hugging Face na primeira execução: `amazon/chronos-bolt-small`, `amazon/chronos-bolt-base`, `amazon/chronos-2`, `google/timesfm-2.5-200m-pytorch` e `Salesforce/moirai-2.0-R-small`. As sementes são fixas: 42 para o LightGBM e o Optuna, 2026 para o bootstrap.

## 2. Parte 1: modelos e fatores externos (`codigo/`)

`bash codigo/roda_tudo.sh` roda tudo, em 10 a 12 horas. Para conferir os resultados sem rodar os modelos de novo, rode só `05` a `09` e `13` a `15` sobre as previsões que já estão em `previsoes/`.

| Script | O que faz |
|---|---|
| `01_dados.py` | Monta o painel de 171 séries a partir das tabelas 8882 e 8880 do SIDRA (`--baixar` baixa de novo) |
| `02_estatisticos.py` | Ingênuo sazonal, ETS, Theta e ARIMA (StatsForecast) |
| `03_fundacionais.py`, `03b_moirai.py` | Chronos-Bolt, TimesFM 2.5 e Moirai 2.0, sem treino |
| `04_lightgbm.py`, `04b_lightgbm_valid.py`, `lgb_base.py` | LightGBM global: busca do Optuna na validação, reajuste anual no teste |
| `05` a `09` | Avaliação, combinações, robustez, camada de decisão (jornaleiro), figuras 1 a 4 e tabelas |
| `10a_baixa_fatores.py`, `10_covariaveis.py` | Baixam e montam o painel de fatores externos com as defasagens de divulgação |
| `11_lightgbm_x.py` | LightGBM com fatores: `real`, `oraculo`, `ablacao`, `shap`, `valid` (seleção de grupos), `selecionado` |
| `12_chronos2.py` | Chronos-2 sem fatores (`uni`), com fatores (`real`) e com os grupos selecionados (`sel`) |
| `13` a `15` | Avaliação dos modelos com fatores, figuras 5 e 6 e tabelas |

`comum.py` define as origens, os quantis e as variantes de robustez, controladas pelas variáveis de ambiente `FM_ORIGENS`, `FM_CTX` e `FM_IMPUTA`. Os dois arquivos intermediários maiores, `resultados/decisoes.parquet` e `resultados/previsoes_avaliadas.parquet`, não vêm no repositório: `07_decisao.py` e `05_avaliacao.py` os regeneram em poucos minutos.

## 3. Parte 2: análises e decisão (`analise/`)

A parte 2 lê o painel, os fatores e as previsões da parte 1 e grava em `resultados/analise/`. As tabelas (CSV e JSON) ficam versionadas; os arquivos `.parquet` são regenerados pelos próprios scripts. Comece por:

```bash
venv/bin/python analise/a0_previsoes_teste.py   # junta as previsões do teste e as combinações (10 s)
```

Cada bloco abaixo corresponde a uma seção do [relatório do estudo](relatorio_do_estudo.md). Dentro de um bloco, rode na ordem da tabela.

Os `.parquet` intermediários (cerca de 300 MB) não vêm no repositório. Em um clone novo, cada script de avaliação precisa rodar depois dos que geram os arquivos que ele lê:

- só `a0`: `a1`, `c1`, `e1`, `f1`, `f2` (e depois `f2b`), `h1`, `j1`, `l1` e `p1`;
- só os dados do repositório: `d1`, `i1` (e depois `i2`), `j0` e `k1`;
- `b1` com os seis modelos: `b2`, e depois `e2` e `g1`; `c3` precisa também de `c2`;
- `f3`: `f3b`;
- `a0`, `b1` com os seis modelos, `f3 cruzado` e `m0`: `m1` a `m4` e `n1`;
- `o1` e `o2`: `o3`.

Rodando os blocos na ordem das tabelas, cada arquivo já existe quando é preciso.

### Perguntas 1 a 7

| Script | O que responde | Saídas principais | Tempo |
|---|---|---|---|
| `a1_assertividade.py` | Assertividade, modelos tradicionais e melhores modelos (seções 1 a 3) | `q1_*`, `q2_*`, `q4_*` | segundos |
| `b1_simulacao_anual.py MODELO` | Simulação ano a ano, previsão em cada dezembro de 2004 a 2025 (seção 4). `MODELO`: `estatisticos`, `lightgbm`, `chronos-bolt-small`, `chronos-bolt-base`, `timesfm` ou `chronos2` | `anual_*.parquet` | 1 a 15 min por modelo |
| `b2_avalia_anual.py` | Avaliação da simulação ano a ano (seção 4) | `q6_*` | segundos |
| `d1_variaveis.py` | Variáveis que se relacionam com as vendas (seção 5) | `q3_*` | 1 min |
| `c1_outliers.py` | Onde estão os outliers e quanto pesam (seção 6) | `outliers_*` | segundos |
| `c2_outliers_tratamento.py LIMITE [estat\|chronos]` | Limpeza dos outliers do histórico na simulação anual (seção 6); no estudo: `3`, `3 chronos` e `5` | `anual_limpo_*` | até 8 min |
| `c3_avalia_limpeza.py` | Com e sem limpeza (seção 6) | `q7_*` | segundos |
| `e1_previsibilidade.py` | O que torna uma série difícil (seção 7) | `previsibilidade_*` | segundos |
| `e2_historico.py`, `e3_curva_historico.py` | Quanto histórico é preciso (seção 7) | `extra_historico_*`, `extra_curva_historico.csv` | minutos |

### Testes de melhoria (seção 9)

| Script | Teste | Saídas principais | Tempo |
|---|---|---|---|
| `f1_combinacao.py` | Combinação inteligente contra a mediana | `t1_*` | minutos |
| `f2_hierarquia.py`, `f2b_hierarquia_movel.py` | Reconciliação hierárquica | `t2_*` | minutos |
| `f3_chronos2_ft.py cruzado\|ft_uni\|ft_cov` e `f3b_avalia_chronos2.py` | Chronos-2 em conjunto, com ajuste fino e com fatores | `c2_*.parquet`, `t3_*` | 3 min (cruzado) a 1 h (ajuste fino) |
| `g1_regime.py` | Alarme de virada da economia | `t4_*` | segundos |
| `h1_confianca.py` | Nota de confiança por previsão | `t5_*` | minutos |
| `i1_rapidos.py`, `i2_ponte.py` | Indicadores rápidos do Banco Central e do Ipeadata | `i1_*`, `i2_ponte.csv` | minutos |
| `j0_eventos.py`, `j1_eventos_teste.py` | Calendário de eventos | `j0_*`, `j1_*` | minutos |
| `k0_baixa_trends.py`, `k1_trends.py` | Google Trends, com um placebo de números aleatórios (o arquivo usado já está em `dados/ext/trends/`) | `k1_*` | minutos |
| `l1_decisao.py` | Otimizar a decisão de estoque | `l1_*` | 2 min |

### Sistema completo e viés (seção 10)

| Script | O que faz | Saídas principais | Tempo |
|---|---|---|---|
| `m0_c2_conjunto_anual.py` | Chronos-2 em conjunto na simulação anual (requer `b1` e `f3 cruzado`) | `anualx_chronos2-conjunto.parquet` | 2 min |
| `m1_vies.py` | Diagnóstico e correção do viés | `m1_*` | segundos |
| `m2_sistema.py` | Sistema de ponta a ponta, passo a passo | `m2_*` | segundos |
| `m3_regra_margem.py`, `m4_resumo_decisao.py` | Regras de margem e resumo da decisão de estoque | `m3_*`, `m4_*` | segundos |

`base.py` e `sistema_util.py` reúnem as funções comuns da parte 2.

### Testes disruptivos (seção 12)

| Script | Teste | Saídas principais | Tempo |
|---|---|---|---|
| `n1_margem_adaptativa.py` | Teste 1: margem adaptativa (conformal adaptativo) | `n1_*` | segundos |
| `o1_m5_prepara.py PASTA_M5` | Teste 5: prepara os dados do Walmart (M5) por produto e loja | `m5_semanal.parquet` | minutos |
| `o2_m5_modelos.py estat\|c2\|c2conj\|lgb\|lgbext` | Teste 5: previsões | `m5_prev_*.parquet`, `m5_importancia_*` | 4 a 23 min por opção |
| `o3_m5_avalia.py` | Teste 5: precisão e decisão de estoque | `m5_precisao.csv`, `m5_comparacoes.csv`, `m5_decisao.csv` | segundos |

### Ponte com o primeiro artigo

| Script | O que faz | Saídas principais | Tempo |
|---|---|---|---|
| `p1_ponte_artigo1.py` | A série do primeiro artigo (Brasil, tecidos, vestuário e calçados) com os modelos deste estudo, o efeito de imputar a pandemia e o erro por ano-alvo (alvos de 2026, posteriores ao lançamento dos modelos pré-treinados) | `p1_serie_artigo1.csv`, `p1_imputacao.csv`, `p1_por_ano_alvo.csv` | segundos |

Os dados do M5 não vêm neste repositório. Baixe `calendar.csv`, `sales_train_evaluation.csv` e `sell_prices.csv` da [cópia pública da Nixtla](https://github.com/Nixtla/m5-forecasts) ou da competição M5 no Kaggle, e passe a pasta para `o1_m5_prepara.py`.

## 4. Conferência

A parte 1 é idêntica ao pacote publicado em outubro de 2026 ([doi:10.5281/zenodo.23500176](https://doi.org/10.5281/zenodo.23500176)), onde foi conferida. `SHA256SUMS.txt` lista o SHA-256 de todos os arquivos de dados.

A parte 2 foi conferida em dezembro de 2026, já nesta organização de pastas. `a0` e os scripts de avaliação (`a1`, `b2`, `c1`, `c3`, `d1`, `e1`, `e2`, `f1`, `f2`, `f2b`, `f3b`, `g1`, `h1`, `i1`, `i2`, `j0`, `j1`, `k1`, `l1`, `m1` a `m4`, `n1` e `o3`) rodaram de novo sobre as previsões já geradas. Dos 81 resultados versionados em `resultados/analise/`, 79 saíram idênticos, byte a byte, aos da execução original. As duas diferenças são conhecidas:

- `l1_decisao.csv`: custos, níveis de serviço e economias não mudam. Os intervalos de confiança das economias (colunas `vs_A_IC_*`, `vs_C_IC_*` e `vs_B_IC_*`) não tinham script guardado; agora `l1_decisao.py` os calcula, por bootstrap com semente 2026, e eles diferem dos da primeira execução em até 3,4 pontos percentuais.
- `k1_trends_correlacoes.csv`: o cálculo das correlações também não tinha script guardado e foi refeito no fim de `k1_trends.py`. Os valores de cada par mudam, mas a mediana fica em 0,078 (antes 0,082), e a conclusão do relatório (mediana 0,08: as buscas quase não se relacionam com a parte das vendas que o histórico não explica) se mantém.

`previsoes_teste.parquet` e `n1_arrependimento.csv` também não tinham script guardado. O novo `a0_previsoes_teste.py` e o trecho acrescentado ao fim de `n1_margem_adaptativa.py` os geram idênticos.

Não foram rodados de novo os scripts que reexecutam modelos ou baixam dados: `b1`, `c2`, `e3`, `f3`, `m0`, `o1`, `o2` e `k0`. A conferência usou as saídas deles da execução original.

**Revisão de 9 de dezembro de 2026.** Código, cálculos e números do relatório foram revisados. Os resultados principais foram recalculados com código independente, a partir das previsões brutas: tabela de assertividade, simulação ano a ano, passos do sistema e custo da decisão de estoque bateram com os arquivos. Mudanças:

- `a1_assertividade.py`: a escolha do melhor modelo de cada série usava erros de alvos ainda não observados na data da escolha. Agora é refeita em cada data só com alvos já observados; o erro relativo dessa regra passou de 0,835 para 0,849 (a combinação continua melhor, 0,808). Os demais arquivos de `a1` não mudaram.
- `k1_trends.py`: acrescentado um placebo, com números aleatórios no lugar das buscas. As linhas antigas de `k1_trends.csv` não mudaram.
- `m1_vies.py`: passa a salvar dois números citados no relatório que não tinham arquivo, `m1_pct_acima_periodo.csv` e `m1_forma_sazonal_por_mes.csv`. As demais saídas não mudaram.
- `j0_eventos.py`: o imposto sobre compras internacionais de até US$ 50 vigorou de ago/2024 a 12/mai/2026, e não até jul/2025, como estava no calendário. Com a correção, `j1` mostra 46% dos meses com evento (antes 44%), com 40% dos outliers; o efeito dos eventos no LightGBM não mudou (erro 0,3% maior). O calendário continua um rascunho a revisar.
- `p1_ponte_artigo1.py`: novo.
- `f3_chronos2_ft.py`: a pasta temporária do ajuste fino deixou de ser um caminho fixo da máquina original. Não foi rodado de novo.

## 5. Revisão do artigo (11 de dezembro de 2026)

A revisão respondeu a um parecer sobre a primeira versão do artigo: separar a descoberta da demonstração, testar o sistema em meses não usados em nenhuma escolha, comparar com uma referência operacional, estender a decisão de estoque para prazo de entrega, refazer os intervalos de confiança com dependência entre séries e entre meses, ampliar o teste por produto e registrar a versão dos pesos pré-treinados.

**Ambientes.** O principal segue `requirements.txt`. O do Moirai segue `requirements-moirai.txt` num ambiente Python 3.11 à parte; o `uni2ts` depende de `antlr4-python3-runtime` 4.9.3, que só existe como código-fonte, então instale com `pip` comum (não só com rodas binárias). Os pesos pré-treinados agora são carregados pelo commit, fixado em `codigo/comum.py` (`REVISOES`); a última alteração de cada repositório é anterior às execuções do estudo.

| Passo | Comando | O que faz | Tempo |
|---|---|---|---|
| Safra nova da PMC | `python analise/r1_safra_nova.py --baixar` | Baixa as tabelas 8880 e 8882 em `dados/safra_2026-12-11/`, guarda os alvos de set e out/2026 e mede as revisões em relação ao painel de 17/10/2026 (`r1_*.csv`) | 1 min |
| Teste em meses novos | `bash codigo/roda_prospectivo.sh` | Teste temporal, refeito depois e não em tempo real: todos os modelos nas origens de ago/2025 a ago/2026 (`FM_ORIGENS=prospectivo`), com hiperparâmetros, membros e regras congelados; previsões em `previsoes/*_prosp.parquet`; tempo, CPU e memória de cada modelo em `r3_tempos.csv` (`codigo/mede.py`) | 35 min |
| Análises da revisão | `bash analise/roda_revisao.sh` | Refaz os intermediários `.parquet` (`a0`, `f3 cruzado`, `b1` com os seis modelos, `m0`), confere a reprodução (`b2` e `m4` devem deixar os CSV versionados iguais) e roda `r2` a `r5` | 45 min |
| M5 ampliado | `bash analise/roda_revisao.sh m5` | `o1` com os segmentos novos, `o2` (estatísticos, Chronos-2 em conjunto, LightGBM com e sem preço; Chronos-2 série a série só na amostra original) e `o3` por segmento | 1,5 h |

| Script | O que faz | Saídas |
|---|---|---|
| `r2_intervalos_dependencia.py` | IC de 95% das comparações principais com sete esquemas de reamostragem: séries (o do estudo, que reproduz os publicados), atividades, UFs, blocos móveis de origens e combinações | `r2_intervalos.csv`, `r2_intervalos_resumo.csv` |
| `r3_teste_prospectivo.py` | Conferência da origem ago/2025 refeita; precisão nos alvos de set e out/2026 (por faixa de horizonte); decisão de estoque do sistema pré-especificado, do sistema completo e da referência operacional (ETS com margem) no teste, no prospectivo e na simulação | `r3_reproducao.csv`, `r3_precisao_prospectiva.csv`, `r3_comparacoes_prospectivas.csv`, `r3_decisao.csv` |
| `r4_prazo_entrega.py` | Decisão com revisão mensal e prazo de entrega de 0, 1 e 2 meses, com três formas de somar as margens dos meses | `r4_prazo_entrega.csv` |
| `r5_requisitos.py` | Tempo, memória, custo de nuvem e licença por modelo; commit, datas e licença de cada repositório de pesos (consulta ao Hugging Face) | `r5_requisitos.csv`, `r5_pesos.csv` |

**Conferência.** A origem de agosto de 2025, refeita no teste em meses novos, deu previsões idênticas às guardadas em todos os 13 modelos (`r3_reproducao.csv`). Os intermediários refeitos (`f3 cruzado`, `b1`, `m0`) reproduziram os arquivos versionados de `b2` (`q6_*`) e `m4` sem nenhuma diferença. O esquema "séries" de `r2` reproduz os intervalos publicados das Tabelas 3 e 6.

**M5 ampliado.** `o1_m5_prepara.py` mantém a amostra original (1.500 produtos-loja, mesma semente) e acrescenta 1.000 intermitentes, 1.000 de histórico curto e os 629 lançamentos (`m5_segmentos.csv`). Como o LightGBM é treinado com todas as séries e o Chronos-2 em conjunto prevê as séries de cada loja juntas, os números da amostra original mudam um pouco em relação à primeira versão.
