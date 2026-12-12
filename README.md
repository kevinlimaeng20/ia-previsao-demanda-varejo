# IA na previsão de demanda: modelos, fatores externos e decisão de estoque no varejo brasileiro

Francisco Kevin Lima Alves (Independent Researcher, Brazil)

Este repositório reúne o código, os dados e os resultados de um estudo sobre previsão de demanda com IA no varejo brasileiro, em duas partes:

- **Parte 1, modelos e fatores externos:** compara modelos pré-treinados usados sem treino (Chronos-Bolt small e base, TimesFM 2.5, Moirai 2.0 e Chronos-2) com métodos estatísticos (ingênuo sazonal, ETS, Theta e ARIMA), um LightGBM global ajustado e combinações. Testa 29 variáveis externas (economia, política, mercado mundial, clima e calendário), alinhadas pela data de divulgação, no LightGBM e no Chronos-2. Cada previsão vira uma decisão de estoque (modelo do jornaleiro).
- **Parte 2, análises e decisão:** responde a perguntas práticas (assertividade, modelos, variáveis, simulação ano a ano, outliers) e testa melhorias para a previsão e para a decisão de estoque. Inclui a margem adaptativa e um teste com dados por produto e loja do Walmart (competição M5).
- **Revisão (dezembro de 2026):** teste temporal em setembro e outubro de 2026, meses não usados em nenhuma escolha, refeito com tudo congelado (não é um teste em tempo real); uma referência operacional (ETS com margem); intervalos de confiança que respeitam a dependência entre séries e entre meses; decisão com prazo de entrega; requisitos de cada modelo; versão dos pesos pré-treinados; e o teste por produto ampliado para itens intermitentes, de histórico curto e lançamentos.

A base são 171 séries mensais do volume de vendas da Pesquisa Mensal de Comércio (PMC/IBGE, do início de cada série, entre 2000 e 2011, até ago/2026), com teste em 38 datas de previsão (jul/2022–ago/2025, 1 a 12 meses à frente) e uma simulação ano a ano de 2004 a 2025.

## Principais resultados

- **Dá para prever com assertividade, combinando modelos.** A mediana dos modelos erra 7,1% ao mês no teste, contra 8,7% de repetir o ano anterior; numa simulação de 20 anos, erra 6,3% no total do ano, contra 8,1%. A vantagem some quando a economia vira.
- **O sistema completo erra 20% a 23% menos que repetir o ano anterior e corta o custo do estoque em 16% a 20%.** Seus componentes foram escolhidos com o teste à vista. Quase todo o ganho de previsão vem do Chronos-2 prevendo as séries em conjunto.
- **Nos meses novos (set e out/2026), cujos valores nenhuma escolha usou, a vantagem de precisão ficou só a 1 a 3 meses à frente; a economia na decisão se manteve.** A 4 a 12 meses, todos os modelos erraram mais que repetir o ano anterior, numa desaceleração que nenhum previu. Ainda assim, o sistema completo com margem pela incerteza, escolhida depois de ver o teste inicial, custou 14% menos que o método tradicional e 8% menos que uma referência operacional (ETS com margem calibrada nos próprios erros). A regra fixada antes das análises de decisão, a combinação de 8 modelos pedindo no próprio quantil, não se distinguiu do método tradicional. Os ganhos de estoque são de simulação, não economia demonstrada numa operação real.
- **Na decisão de estoque, a margem pesa mais que o modelo.** Pedir a previsão central custou 35% a 61% mais que o método tradicional. Uma margem proporcional à incerteza de cada série custou cerca de 6% menos que uma margem igual para todas.
- **A margem adaptativa (conformal adaptativo) foi a regra de pedido mais estável:** nunca ficou mais de 1,5% atrás da melhor regra em nenhum período testado, contra até 8,3% da faixa crua dos modelos.
- **Por produto (Walmart), a forma de pedir continua pesando mais que o modelo, mas o ganho encolhe quando falta histórico.** O Chronos-2 em conjunto errou de 3,0% a 6,5% menos que a média móvel por produto e 22% menos por departamento. Com a mesma regra do estudo com o IBGE, o custo ficou 6,3% abaixo do estoque de segurança clássico nos produtos estabelecidos, só 1,2% a 2,9% abaixo nos de histórico curto e nos lançamentos, e 11,4% por departamento. Regras escolhidas depois de ver este teste rendem mais, mas são exploratórias.
- **Não ajudaram:**
  - ajuste fino do modelo pré-treinado, que piorou de 4% a 11%;
  - indicadores rápidos do Banco Central e do Ipeadata, que pioraram 3%;
  - Google Trends e calendário de eventos, sem ganho;
  - limpar outliers e corrigir o viés automaticamente, que pioraram.

## Documentos

| Documento | O que traz |
|---|---|
| [Relatório do estudo](docs/relatorio_do_estudo.md) | Perguntas, tabelas e conclusões das duas partes |
| [Guia em 8 passos](docs/guia_8_passos.md) | Como aplicar o método numa empresa, com o exemplo em Python |
| [Como reproduzir](docs/como_reproduzir.md) | Ambientes, ordem dos scripts, tempos e conferência |
| [Dados](dados/README.md) | Fontes e datas de extração de cada arquivo |

## Estrutura

| Pasta | Conteúdo |
|---|---|
| `codigo/` | Parte 1: scripts numerados na ordem de execução e `roda_tudo.sh` |
| `analise/` | Parte 2: scripts das perguntas (`a`–`e`), dos testes de melhoria (`f`–`l`), do sistema completo (`m`) e dos testes disruptivos (`n`–`o`) |
| `dados/` | Painel da PMC, arquivos brutos do SIDRA e dos fatores externos, painel de fatores, indicadores rápidos do Ipeadata e Google Trends |
| `previsoes/` | Previsões da parte 1 (decis de todos os métodos e variantes: teste, validação, robustez e fatores externos) |
| `resultados/` | Tabelas da parte 1; as da parte 2 ficam em `resultados/analise/` |
| `figuras/`, `tabelas/` | Figuras e tabelas da parte 1 |
| `logs/` | Registros de execução da parte 1, com os tempos |
| `exemplos/` | Exemplo mínimo do guia: previsão com IA e quantidade a pedir |
| `docs/` | Relatório, guia e instruções de reprodução |

## Como reproduzir

```bash
python3.13 -m venv venv && venv/bin/pip install -r requirements.txt
bash codigo/roda_tudo.sh                       # parte 1 completa: 10 a 12 horas em CPU
venv/bin/python analise/a0_previsoes_teste.py  # parte 2: base do período de teste
venv/bin/python analise/a1_assertividade.py    # e assim por diante: veja docs/como_reproduzir.md
```

Rode tudo a partir da raiz do repositório. Na parte 1, os scripts de avaliação conferem os resultados sem rodar os modelos de novo, usando as previsões que já estão em `previsoes/`. Na parte 2, parte das avaliações lê previsões intermediárias que não vêm no repositório e precisa antes dos scripts que as geram; a ordem está em [Como reproduzir](docs/como_reproduzir.md).

## Versões anteriores e trabalho relacionado

- A parte 1 foi publicada antes, em outubro de 2026, como pacote de reprodução próprio: [fm-external-factors-pmc](https://github.com/kevinlimaeng20/fm-external-factors-pmc) ([doi:10.5281/zenodo.23500176](https://doi.org/10.5281/zenodo.23500176)). Este repositório traz aquele conteúdo sem mudanças e acrescenta a parte 2.
- Primeiro artigo, só com tecidos, vestuário e calçados: Alves (2026), *Revista Tópicos*, v. 4, n. 38 ([doi:10.70773/revistatopicos/792986326](https://doi.org/10.70773/revistatopicos/792986326)); código em [ia-demanda-sazonal-pmc](https://github.com/kevinlimaeng20/ia-demanda-sazonal-pmc). `analise/p1_ponte_artigo1.py` refaz, com os modelos deste estudo, a série usada nele.

## Uso de IA generativa

- **Parte 1:** um assistente de IA generativa (Claude, da Anthropic) ajudou a escrever e depurar o código, rodar os cálculos e redigir o texto. O autor desenhou o estudo, revisou o código e conferiu os resultados.
- **Parte 2:** o autor definiu as perguntas e os testes e acompanhou as análises. O mesmo assistente escreveu e executou o código, conferiu os números contra os arquivos de resultados e redigiu os documentos.
- **Revisão de dezembro de 2026:** o autor recebeu o parecer, definiu a ordem de prioridade e aprovou o plano. O mesmo assistente planejou e executou as análises, escreveu o código, reescreveu o artigo e os documentos e conferiu os números contra os arquivos de resultados.
- **Calendário de eventos:** foi montado por IA de linguagem a partir de conhecimento geral (`analise/j0_eventos.py`) e é um rascunho a revisar.

## Licença e citação

Código sob a licença MIT (`LICENSE`). Os dados de origem seguem os termos de cada fonte, que deve ser citada. Para citar este trabalho, use `CITATION.cff`.
