# Dados

Todos os dados de origem são públicos. Eles estão aqui sem alteração, para reprodução, e cada fonte deve ser citada. `SHA256SUMS.txt`, na raiz, lista o SHA-256 de cada arquivo.

## Vendas (parte 1)

- **Fonte:** IBGE, Pesquisa Mensal de Comércio, tabelas 8882 e 8880 do SIDRA (variável 7169, índice de volume 2022 = 100, sem ajuste sazonal), extraídas em 17/10/2026.
- **Painel:** `painel_pmc.csv` tem as 171 séries mensais, sem lacunas, do primeiro mês de cada uma até ago/2026. As séries começam em jan/2000 (93), 2003 (4), 2004 (48) ou 2011 (26), conforme a atividade e a UF.
- **Safra nova:** `safra_2026-12-11/` tem as mesmas tabelas baixadas de novo em 11/12/2026, já com set e out/2026. Serve ao teste em meses novos (`analise/r1_safra_nova.py`), que usa só os valores desses dois meses, e para medir as revisões dos meses anteriores.

## Fatores externos (parte 1)

Os arquivos brutos estão em `ext/` (extraídos em 19/10/2026) e o painel montado, com as defasagens de divulgação, em `covariaveis.parquet` (descrição de cada variável em `covariaveis_meta.csv`).

- IBGE/SIDRA: IPCA; desemprego e rendimento do trabalho da PNAD Contínua.
- Ipeadata: séries do Banco Central, do FMI, da Fecomércio-SP e da CNC, e o salário mínimo real.
- Ministério do Desenvolvimento Social, VIS DATA: repasses do Bolsa Família e do Auxílio Brasil.
- Índices de incerteza de política econômica de Baker, Bloom e Davis (2016) e Davis (2016), em policyuncertainty.com.
- NASA POWER: temperatura e chuva diárias nas 27 capitais (coordenadas em `capitais.csv`).

## Indicadores rápidos (parte 2): `ext/rapidos/`

19 séries mensais baixadas da API do [Ipeadata](http://www.ipeadata.gov.br) em novembro de 2026. O nome de cada arquivo é o código da série no Ipeadata. `analise/i1_rapidos.py` usa 16 delas:

| Código | Indicador |
|---|---|
| `FENABRAVE12_VENDVETOT12` | Emplacamentos de veículos |
| `ANFAVE12_LICVETOT12` | Licenciamentos de veículos |
| `ABPO12_PAPEL12` | Expedição de papelão ondulado |
| `BM12_PMPPM12` | Papel-moeda em poder do público (Banco Central) |
| `BM12_CCAPF12` | Concessões de crédito a pessoas físicas (Banco Central) |
| `PNADC12_OCUPCOMM12` | Ocupados no comércio (PNAD Contínua) |
| `CNC12_ICF12` | Intenção de consumo das famílias (CNC) |
| `CNC12_ICEC12` | Confiança do empresário do comércio (CNC) |
| `CNC12_PEICT12` | Famílias endividadas (CNC) |
| `ELETRO12_CEECOM12`, `ELETRO12_CEERES12` | Consumo de energia elétrica no comércio e nas residências |
| `ANP12_CGASOL12`, `ANP12_COLDIE12` | Consumo de gasolina e de óleo diesel |
| `FCESP12_IICF12` | Expectativas do consumidor (Fecomércio-SP) |
| `BM12_IPCAEXP1212` | Expectativa de inflação para 12 meses (Banco Central) |
| `FGV12_ICSTSA12` | Confiança da construção (FGV) |

Os três arquivos `ABCR12_FLUXO*` (fluxo de veículos em pedágios) foram baixados mas não entraram nos testes.

## Google Trends (parte 2): `ext/trends/trends.csv`

Brasil, 20 termos ligados às atividades do varejo, mensal de jan/2004 a nov/2026, baixado pelo autor em novembro de 2026 com `analise/k0_baixa_trends.py`. O Trends é uma amostra e é reescalado a cada consulta, então um novo download dá valores um pouco diferentes.

## Walmart, competição M5 (parte 2)

Não vem neste repositório. Veja [Como reproduzir](../docs/como_reproduzir.md).
