# IA na previsão de demanda: o que 171 séries do varejo mostram

*Francisco Kevin Lima Alves (Independent Researcher, Brazil) · versão de 12 de dezembro de 2026*

Sim, dá para prever demanda com IA de forma assertiva: combinando modelos, o erro médio mensal fica em 7,1% no teste 2022–2025, contra 8,7% de repetir o ano anterior; numa simulação de 20 anos, o total do ano erra 6,3%, contra 8,1%. Mas a vantagem vem de combinar modelos, não de um único modelo "mágico", e some quando a economia vira.

> **Revisão de dezembro de 2026.** Num teste temporal com setembro e outubro de 2026, meses cujos valores nenhuma escolha do estudo usou (refeito depois, não em tempo real), a vantagem de precisão só se manteve a 1 a 3 meses à frente; a economia na decisão de estoque, com uma margem escolhida depois de ver o teste inicial, se manteve. Os ganhos de estoque são de simulação, não economia demonstrada numa operação real. A seção 13 traz esse teste, uma referência operacional, intervalos que respeitam a dependência entre séries, a decisão com prazo de entrega, os requisitos de cada modelo e o teste por produto ampliado.

## 1. É possível prever com assertividade?

Sim: a melhor abordagem acerta o mês dentro de ±10% em 79% das previsões e erra em média 7,1%, 18% menos que repetir o ano anterior. São 77.976 previsões por modelo (171 séries, 38 meses de origem entre jul/2022 e ago/2025, de 1 a 12 meses à frente).

| Modelo | Tipo | Erro médio (MAPE, %) | Erro típico (mediana, %) | Dentro de ±5% | Dentro de ±10% | Erro relativo ao ingênuo |
| --- | --- | --- | --- | --- | --- | --- |
| Combinação (todos) | Combinação | 7,1 | 4,4 | 54,9% | 78,9% | 0,81 |
| LightGBM + fatores sel. | IA treinada | 7,5 | 4,3 | 55,3% | 78,5% | 0,81 |
| Chronos-2 | IA pré-treinada | 7,4 | 4,6 | 53,2% | 77,9% | 0,84 |
| LightGBM (sem fatores) | IA treinada | 7,7 | 4,5 | 53,6% | 77,8% | 0,84 |
| Moirai 2.0 | IA pré-treinada | 7,4 | 4,7 | 52,5% | 77,7% | 0,86 |
| ARIMA | Estatístico | 8,0 | 4,8 | 51,6% | 75,1% | 0,88 |
| TimesFM 2.5 | IA pré-treinada | 7,7 | 4,8 | 51,1% | 75,9% | 0,88 |
| ETS | Estatístico | 8,1 | 5,0 | 49,8% | 74,9% | 0,91 |
| Theta | Estatístico | 8,1 | 5,0 | 50,0% | 74,6% | 0,95 |
| Chronos-Bolt P | IA pré-treinada | 8,5 | 5,2 | 48,2% | 73,5% | 0,96 |
| Ingênuo sazonal (repetir o ano anterior) | Referência | 8,7 | 5,7 | 44,4% | 72,4% | 1,00 |

- **Horizonte:** a combinação erra 5,5% um mês à frente e 8,0% doze meses à frente; repetir o ano anterior fica entre 8,4% e 9,2% em qualquer horizonte.
- **Agregação:** séries do Brasil erram 4,0%; séries de estados, 7,4%. Quanto mais agregado, mais previsível.
- **Faixa de incerteza:** a faixa de 80% da combinação contém o valor real em 90% dos casos (um pouco larga, mas segura); a do LightGBM com fatores, em 82%.
- **Limite:** 10% das previsões ainda erram mais de 16%. Assertivo não é infalível.

## 2. Os modelos tradicionais ainda são os mais eficientes?

Não mais, mas a diferença é moderada: a melhor IA erra 5% a 8% menos que o melhor modelo estatístico (ARIMA), e os estatísticos continuam à frente em anos de ruptura. Comparação pareada série a série, com intervalo de confiança de 95% por bootstrap das 171 séries.

| Comparação (A contra B) | Erro de A ÷ erro de B | IC 95% | Séries em que A vence |
| --- | --- | --- | --- |
| Combinação (todos) × ARIMA | 0,916 | 0,896–0,937 | 71% |
| LightGBM + fatores × ARIMA | 0,919 | 0,894–0,945 | 65% |
| Chronos-2 × ARIMA | 0,950 | 0,927–0,974 | 59% |
| Moirai 2.0 × ARIMA | 0,972 | 0,945–1,000 | 46% |
| Chronos-2 × LightGBM + fatores | 1,034 | 1,010–1,061 | 42% |
| Combinação (todos) × LightGBM + fatores | 0,997 | 0,974–1,022 | 53% |

- **IA treinada nos próprios dados (LightGBM) vence a IA pré-treinada** (Chronos-2) por 3%, porque aprende com as 171 séries juntas e com os fatores econômicos.
- **IA pré-treinada é a melhor opção "sem esforço":** o Chronos-2 bate o ARIMA sem nenhum treino nem ajuste, só recebendo o histórico.
- **Nem toda IA ganha:** os Chronos-Bolt (geração anterior) ficam atrás do ARIMA e do ETS.
- **Na recessão de 2015–2016** o ETS errou 10,8% ao mês e o LightGBM 13,9% (seção 4): em mudança brusca de tendência, o modelo simples reage melhor.

## 3. Quais são os melhores modelos?

O melhor é a combinação (mediana) de todos os modelos; individualmente, LightGBM com fatores econômicos e Chronos-2. Escolher "o melhor modelo de cada série" pelo desempenho passado sai pior que combinar: erro relativo 0,849 contra 0,808, com a escolha refeita em cada data só com os alvos já observados (o oráculo, que sabe o futuro, chegaria a 0,714).

| Atividade (Brasil + estados) | Melhor modelo | Erro do melhor (%) | Erro da combinação (%) | Erro do ingênuo (%) |
| --- | --- | --- | --- | --- |
| Varejo total | LightGBM + fatores | 3,1 | 3,2 | 4,1 |
| Super/hipermercados, alimentos e bebidas | LightGBM + fatores sel. | 3,2 | 3,3 | 4,5 |
| Hiper e supermercados | LightGBM + fatores sel. | 3,5 | 3,6 | 4,9 |
| Farmácia, perfumaria e cosméticos | LightGBM + fatores | 3,9 | 3,9 | 6,6 |
| Combustíveis e lubrificantes | Combinação | 5,2 | 5,2 | 7,3 |
| Tecidos, vestuário e calçados | Chronos-2 | 6,0 | 6,4 | 6,9 |
| Móveis e eletrodomésticos | Combinação | 6,6 | 6,6 | 7,5 |
| Eletrodomésticos | LightGBM + fatores sel. | 7,7 | 7,7 | 9,1 |
| Outros artigos pessoais e domésticos | Combinação (top-3) | 8,4 | 8,6 | 10,6 |
| Móveis | Combinação | 9,5 | 9,5 | 11,3 |
| Livros, jornais e papelaria | LightGBM + fatores | 14,4 | 14,6 | 15,2 |
| Escritório, informática e comunicação | Combinação (pré-treinados) | 17,4 | 17,7 | 22,4 |

- **Bens essenciais e de consumo recorrente** (alimentos, farmácia) são previstos com erro de 3% a 4%; **bens duráveis e de nicho** (informática, livros), com 14% a 17%.
- Em todas as atividades a combinação fica a no máximo 0,4 ponto do melhor modelo, sem precisar saber de antemão qual é ele.
- **Dezembro** é o mês mais difícil; nele o LightGBM com fatores (7,3%) supera a combinação (8,2%).

## 4. E se tivéssemos aplicado nos anos anteriores?

Teria funcionado bem na maior parte dos anos: prevendo em cada dezembro os 12 meses seguintes, só com os dados daquela época, a combinação erraria o total do ano em 6,3% e o mês em 8,1%, e venceria todos os modelos em 11 dos 20 anos. Ficaria longe nos anos de virada econômica.

*Gráfico no documento original: simulação ano a ano (PMC/IBGE, 171 séries, previsões de dez/2004 a dez/2024). Dados em [`q6_mape_mensal_por_ano.csv`](../resultados/analise/q6_mape_mensal_por_ano.csv) e [`q6_erro_total_anual_por_ano.csv`](../resultados/analise/q6_erro_total_anual_por_ano.csv).*

- **Em anos normais** o total anual erra 4% a 6%. **Nas viradas** (2015, 2017, 2020) sobe para 11% a 13%, e em 2015 e 2017 repetir o ano anterior foi até melhor.
- **Faixa de incerteza:** a faixa de 80% da combinação conteve o valor real em 79% dos meses, calibrada; a dos modelos estatísticos sozinhos, em 67% a 71%.
- **Por modelo** (erro mensal, 20 anos sem a pandemia): combinação 8,1%, Chronos-2 8,4%, TimesFM 8,6%, LightGBM 8,8%, ETS 8,8%, Theta 8,9%, ARIMA 9,4%, repetir o ano anterior 9,9%.

Erro médio mensal por fase da economia (%):

| Fase | Combinação | Chronos-2 | LightGBM | ETS | Repetir o ano anterior |
| --- | --- | --- | --- | --- | --- |
| Crescimento 2005–2008 | 7,6 | 8,3 | 7,8 | 8,3 | 10,5 |
| Crise 2009 | 6,5 | 7,1 | 7,0 | 7,3 | 8,8 |
| Expansão 2010–2014 | 6,7 | 7,1 | 7,0 | 7,9 | 9,0 |
| Recessão 2015–2016 | 11,9 | 11,7 | 13,9 | 10,8 | 12,2 |
| Recuperação 2017–2019 | 8,9 | 9,4 | 9,9 | 9,4 | 10,3 |
| Pandemia 2020–2021 | 22,4 | 23,4 | 24,7 | 23,0 | 25,0 |
| Pós-pandemia 2022–2026 | 7,8 | 8,0 | 8,5 | 9,1 | 9,3 |

## 5. Quais variáveis impactam as vendas?

As variáveis de bolso do consumidor mandam: emprego, confiança, inadimplência, crédito e renda. Clima quase não pesa no varejo mensal. Somar os fatores externos ao LightGBM reduz o erro em cerca de 3% (erro relativo 0,836 → 0,808): ajuda, mas a maior parte da previsão vem do próprio histórico.

*Gráfico no documento original: importância SHAP do LightGBM com fatores no teste (29 variáveis externas). Dados em [`q3_importancia_variaveis.csv`](../resultados/analise/q3_importancia_variaveis.csv).*

Três testes diferentes apontam as mesmas variáveis:

| Variável | Peso no modelo (SHAP) | Correlação com o crescimento das vendas | Antecedência mais forte | Antecede as vendas (Granger, % das séries do Brasil) |
| --- | --- | --- | --- | --- |
| Desemprego | 1º | −0,27 | mesmo mês | 25% |
| Confiança do consumidor | 2º | +0,30 | 12 meses antes | 17% |
| Crédito às famílias | 4º | +0,32 | mesmo mês | 17% |
| Inflação 12 meses | 6º | −0,30 | 3 meses antes | 58% |
| Salário mínimo real | 7º | +0,28 | 1 mês antes | 42% |
| Câmbio | 8º | −0,30 | 9 meses antes | 0% |
| Selic | 15º | −0,25 | 1 mês antes | 8% |
| Atividade econômica (IBC-Br) | 17º | +0,37 | mesmo mês | 17% |
| Clima (chuva, temperatura) | 24º ou pior | abaixo de 0,08 | — | 0% |

- **Correlação:** mediana entre as 171 séries do crescimento anual das vendas contra a variável, 2012–2026 sem a pandemia. **Granger:** teste de que a variável ajuda a prever as vendas além do próprio passado, 12 séries do Brasil, 2012–2019, correção de Bonferroni.
- **Sinais esperados:** desemprego, inflação, juros e câmbio alto reduzem vendas; renda, crédito e confiança aumentam.
- **Para prever, o que importa é a antecedência:** confiança e câmbio avisam com 9 a 12 meses; inflação e salário mínimo, com 1 a 3. Desemprego e IBC-Br andam junto com as vendas, úteis para entender o mês, menos para antecipá-lo.

## 6. Outliers: quanto pesam e se vale limpá-los

Outliers pesam muito: são 7% dos meses previstos, mas 16% de todo o erro, e um mês atípico erra 2,3 vezes mais que um mês normal. Mesmo assim, "limpar" o histórico antes de prever não ajudou os modelos estatísticos; só ajudou um pouco o Chronos-Bolt.

**Quanto acontecem.** Um mês é outlier quando se afasta mais de 3 desvios robustos do esperado (tendência + sazonalidade). Isso ocorre em 10% dos meses de 2000 a 2026 (8,4% fora da pandemia). Os eventos que atingiram mais séries ao mesmo tempo foram abr/2020 (82% das séries, queda mediana de 31%), mai/2020 (75%), mar/2020 (61%) e mar/2003 (59%). Por atividade, vai de 8,6% (alimentos) a 12,6% (livros).

**Quanto influenciam o erro** (combinação, teste 2022–2025):

- Mês previsto normal: 6,5% de erro. Mês previsto outlier: 15,3%. Outlier extremo (mais de 5 desvios): 19,5%.
- Histórico recente limpo: 5,4%. Histórico com algum outlier nos últimos 12 meses: 8,4%. O choque contamina também as previsões seguintes.
- Os 5% maiores erros respondem por 27% do erro total.

**Limpar o histórico ajuda?** Teste na simulação ano a ano (2005–2026, sem 2020–2021): antes de cada previsão, os outliers detectados só com dados até aquela data são trocados pelo valor esperado.

| Modelo | Corte | Erro sem limpeza (%) | Erro com limpeza (%) | Mudança | Séries que melhoram | Faixa de 80% acerta (sem → com) |
| --- | --- | --- | --- | --- | --- | --- |
| ETS + Theta + ARIMA | 3 desvios | 9,03 | 9,23 | 2,2% pior | 33% | 69% → 58% |
| ETS + Theta + ARIMA | 5 desvios | 9,03 | 9,08 | 0,6% pior | 44% | 69% → 62% |
| ARIMA | 3 desvios | 9,36 | 9,93 | 6,0% pior | 29% | 69% → 55% |
| Chronos-Bolt P | 3 desvios | 9,98 | 9,74 | 2,4% melhor | 71% | 76% → 72% |

- **Por que piora:** parte do que parece outlier é mudança real de patamar (ex.: 2016, 2021–2022). Apagando-a, o modelo subestima a volatilidade e a faixa de incerteza fica estreita demais.
- **Recomendação:** não apagar outliers automaticamente. Melhor marcar os eventos conhecidos (pandemia, greves) para o modelo e combinar modelos, que já dilui o efeito.

## 7. O que torna uma série difícil e quanto histórico é preciso

A dificuldade de uma série se mede antes de prever: o ruído do histórico explica a maior parte do erro, e menos de 5 anos de dados custa caro. Com 5 anos ou mais, mais histórico ajuda pouco.

**Ruído do histórico × erro.** Características medidas só até jun/2022 (antes do teste) explicam 59% da variação do erro entre séries. As mais ligadas ao erro (correlação de Spearman) são o ruído irregular (0,81) e a volatilidade do crescimento anual (0,80). Força da sazonalidade (−0,54) e anos de histórico (−0,59) reduzem o erro.

| Quartil de ruído do histórico | Erro da combinação (%) |
| --- | --- |
| 1 (menos ruído) | 3,2 |
| 2 | 4,6 |
| 3 | 8,9 |
| 4 (mais ruído) | 12,0 |

A série mais fácil é o varejo total do Brasil (1,75% de erro); as mais difíceis são informática em BA, MG e DF (31% a 33%) e livros em CE e ES (cerca de 26%).

**Quanto histórico é preciso.** Experimento controlado: as mesmas 145 séries e as mesmas 6 datas de previsão (dez/2016–2018 e dez/2022–2024), mudando só quantos anos de dados o modelo recebe. Erro médio mensal (%):

| Histórico entregue | ETS | Theta | Chronos-Bolt P | Chronos-2 |
| --- | --- | --- | --- | --- |
| 3 anos | 11,9 | 12,1 | 12,4 | 9,5 |
| 5 anos | 9,3 | 10,4 | 10,1 | 8,5 |
| 8 anos | 9,3 | 9,4 | 9,5 | 8,7 |
| 12 anos | 9,3 | 9,3 | 9,2 | 8,5 |
| Tudo (16 a 25 anos) | 8,9 | 9,0 | 9,2 | 8,3 |

- De 3 para 5 anos o erro cai de 0,9 a 2,6 pontos; de 5 anos para tudo, só 0,2 a 1,4 ponto.
- **O Chronos-2 é o que melhor lida com pouco histórico:** com 3 anos ele erra 9,5%, contra 11,9% do ETS com os mesmos 3 anos, e fica perto do ETS com o histórico completo (8,9%). É a principal vantagem prática da IA pré-treinada para produtos novos.

## 8. Como usar a IA para prever demanda na prática

O caminho que funcionou aqui cabe em seis passos, e o mais importante é o último: medir contra uma referência simples antes de confiar.

1. **Organize o histórico mensal** de cada item (produto, loja, região), sem buracos. Ao menos 5 anos se possível; com menos de 3, use um modelo pré-treinado.
2. **Comece com um modelo pré-treinado (Chronos-2)**: entrega o histórico e recebe a previsão com faixa de incerteza, sem treinar nada. Roda em um computador comum.
3. **Rode em paralelo modelos estatísticos** (ETS, ARIMA, Theta) com uma biblioteca como statsforecast. São rápidos e seguram melhor as viradas bruscas.
4. **Se tiver muitos itens, treine um LightGBM global** com todas as séries juntas e alguns fatores externos (desemprego, confiança, crédito, inflação, calendário). É o modelo individual mais preciso, mas exige mais trabalho.
5. **Use a mediana das previsões** como número oficial e a faixa de 10% a 90% como margem para estoque e orçamento.
6. **Valide no passado antes de usar**: simule previsões em datas antigas, compare com o que aconteceu e com "repetir o ano anterior". Se não ganhar dessa referência, não use.

Onde ter cuidado: em choques (pandemia, recessão) nenhum modelo prevê a virada. Revise a previsão todo mês e não apague outliers automaticamente.

## 9. Testes de melhoria: o que funcionou e o que não

De cinco ideias testadas para reduzir o erro, duas valeram a pena: fazer o Chronos-2 prever as 171 séries em conjunto (erro 6,1% menor, sem treino) e dar uma nota de confiança a cada previsão. Pesos aprendidos, hierarquia e alarme de virada renderam menos de 1%.

| Ideia testada | Resultado contra a referência | IC 95% | Veredito |
| --- | --- | --- | --- |
| Chronos-2 prevendo as séries em conjunto (cross-learning) | erro 6,1% menor que o Chronos-2 normal; relativo ao ingênuo 0,836 → 0,785 | 4,7% a 7,5% | Adotar |
| Chronos-2 com ajuste fino nas 171 séries (1.000 passos; com 6 fatores externos fica 10,7% pior, 0,925) | erro 4,3% maior que o Chronos-2 normal (0,872) | 2,3% a 6,5% pior | Descartar nesta configuração |
| Mediana de 12 modelos (a combinação original mais Chronos-2, os dois LightGBM com fatores e o ingênuo) | erro 4,2% menor que a combinação original | 3,3% a 5,1% | Adotar |
| Pesos aprendidos por série e horizonte | erro 0,7% menor que a mediana simples | 0,1% a 1,2% | Ganho pequeno |
| Empilhamento (modelo que aprende a combinar) | erro 6,8% maior que a mediana | 4,4% a 9,2% pior | Descartar |
| Reconciliação hierárquica, pesos fixos | erro 0,9% maior | 0,3% a 1,8% pior | Descartar |
| Reconciliação hierárquica, pesos reestimados a cada mês | erro 0,2% menor (1,1% nos totais dos estados) | 0,0% a 0,5% | Ganho pequeno |
| Troca de pesos IA × estatísticos guiada por sinais de regime | erro 0,7% menor que a mediana (2012–2026) | 0,5% a 0,9% | Ganho pequeno |
| Regra de alarme (mais de 50% das séries em queda) | erro 0,2% maior | −0,2% a 0,5% | Descartar |

**Por que o alarme de virada falhou.** Em dez/2014 nenhum sinal apontava a recessão de 2015: 46% das séries em queda, confiança ainda sem colapso. O alarme tocou em 2016 e 2017 (atrasado) e em 2022 (falso). Nos três anos de virada os estatísticos erraram 4,9% menos que a mediana, mas nenhum sinal testado antecipa o ano ruim: a maior correlação com o erro do ano seguinte foi 0,31 (inflação), não significativa em 21 anos.

**Nota de confiança.** Um modelo estima o erro de cada previsão com o que se sabe na data: largura da faixa dos modelos, ruído do histórico, erro recente da série, discordância entre modelos. Resultado nas 26 últimas datas do teste (53.352 previsões):

| Faixa de confiança | Parcela das previsões | Erro médio (%) | Dentro de ±10% | Erram mais de 20% |
| --- | --- | --- | --- | --- |
| A (mais confiáveis) | 25% | 2,7 | 98,5% | 0,1% |
| B | 25% | 4,3 | 92,2% | 0,7% |
| C | 25% | 6,4 | 80,1% | 2,6% |
| D | 15% | 9,2 | 65,3% | 9,4% |
| E (menos confiáveis) | 10% | 16,2 | 44,8% | 26,6% |

- Dos 5% maiores erros, 82% estavam nas faixas D ou E antes de acontecer.
- **Faixas de incerteza:** calibradas pela nota, as faixas de 80% ficam 23% mais estreitas que as dos modelos (largura média 22,8% contra 29,6%) e contêm o valor real em 83% dos casos, de 81% a 89% conforme a faixa de A a E. Uma largura única para todas as séries acerta 99% na faixa A e 48% na E.
- **Ressalva:** a nota aprendida ordena as previsões quase igual à simples largura da faixa que os modelos já entregam (correlação com o erro 0,47 contra 0,49). O ganho está em calibrar e traduzir em faixas, não em um sinal novo.

**Dados novos: indicadores rápidos e eventos.** Nenhum dos dois reduziu o erro nestes dados mensais agregados.

| Teste | Resultado | Leitura |
| --- | --- | --- |
| LightGBM + 16 indicadores rápidos (Ipeadata/Banco Central) | erro 3,2% maior que o modelo atual (IC 2,2% a 4,1%); sem ganho 1 mês à frente | Mais variáveis nacionais, várias com histórico curto, só acrescentam ruído |
| Idem + valor do mês seguinte dos indicadores que saem antes da PMC | erro 1,9% maior; 1 mês à frente igual ao atual | Saber o mês corrente de confiança, câmbio e juros não ajuda |
| Modelo-ponte, Brasil, 1 mês à frente, com o indicador do próprio mês (caso mais favorável) | melhores: diesel −4,9%, concessões de crédito −4,6%, papelão −2,9%, licenciamentos −2,1% | Teto baixo, e diesel e crédito saem depois da PMC |
| Calendário de eventos: explica os outliers? | meses com evento são 46% do total e têm 40% dos outliers | Não concentra; só pandemia, enchentes no RS e saques do FGTS de 2019–2020 se destacam |
| LightGBM + eventos anunciados com antecedência | erro 0,3% maior (IC 0,1% a 0,6%) | Poucos casos de cada evento para o modelo aprender |

- Indicadores usados: emplacamentos e licenciamentos de veículos, papelão ondulado, papel-moeda, concessões de crédito, ocupados no comércio, intenção de consumo, confiança do comércio e da construção, endividamento, energia, gasolina, diesel, expectativas do consumidor e de inflação.
- O calendário tem 28 eventos (Copas, saques do FGTS, IPI reduzido, 13º antecipado, greve dos caminhoneiros e outros) e foi montado por IA de linguagem com conferência pontual: é um rascunho a revisar. Os maiores choques simultâneos fora da pandemia (2002–2003) não têm evento associado nele.
- Google Trends (20 termos por atividade, Brasil, 2004–2026): sem ganho. No LightGBM o erro ficou 0,1% maior; com números aleatórios no lugar das buscas (placebo), ficou 0,1% menor, e as duas diferenças estão dentro do ruído; as buscas quase não se correlacionam com a parte das vendas que o histórico não explica (mediana 0,08). Não testados: vendas no cartão, fluxo em pedágios, notícias, Trends por estado. O efeito de eventos pode aparecer em dados diários ou por produto, que este painel não tem.

**Decisão de estoque: a margem pesa mais que o modelo.** Pedindo a previsão mais uma margem calibrada pela incerteza de cada série, o custo do erro cai 49% frente a pedir só a previsão e 15,5% frente ao método tradicional (repetir o ano anterior + margem), quando faltar custa 9 vezes mais que sobrar (nível de serviço de 90%).

| Regra de pedido (serviço alvo 90%) | Custo do erro (% das vendas) | Meses sem falta | Economia vs. pedir a previsão |
| --- | --- | --- | --- |
| Pedir a previsão central | 3,3 | 44% | — |
| Repetir o ano anterior + margem histórica | 2,0 | 90% | 39% |
| Faixa dos próprios modelos | 1,9 | 94% | 44% |
| Previsão + margem igual para todas as séries | 1,8 | 89% | 46% |
| Previsão + margem pela incerteza de cada série | 1,7 | 92% | 49% |
| Modelo treinado direto para o custo | 1,8 | 84% | 46% |

- A margem pela incerteza mantém o serviço nas séries ruidosas (93%); a margem igual para todas cai para 82% nelas.
- Com custos iguais de falta e sobra (nível de 50%), nenhuma margem ajuda.
- A previsão central ficou acima do real em só 44% dos meses neste teste. A investigação da seção 10 mostrou que isso vem de 2024 e da inclusão do ingênuo na mediana, não de um viés estável.

## 10. Sistema completo de ponta a ponta

Juntando as melhorias confirmadas, o sistema erra 20% a 23% menos que repetir o ano anterior e reduz o custo do estoque em 16% a 20%, nos dois bancos de prova. A correção automática do viés piorou a previsão e ficou de fora. Quase todo o ganho de previsão vem com um único modelo: o Chronos-2 prevendo as séries em conjunto.

**Montagem passo a passo** (teste: 26 datas de jul/2023 a ago/2025; simulação: previsões de cada dezembro, alvos de 2008 a 2026 sem 2020–2021):

| Passo | Erro médio, teste (%) | Erro relativo ao ingênuo, teste | Erro médio, simulação (%) | Erro relativo ao ingênuo, simulação |
| --- | --- | --- | --- | --- |
| R0. Tradicional: repetir o ano anterior | 8,12 | 1,00 | 9,84 | 1,00 |
| R1. Combinação original do estudo (8 modelos) | 6,57 | 0,81 | 8,13 | 0,81 |
| R2. + LightGBM com fatores | 6,39 | 0,78 | — | — |
| R3. + Chronos-2 em conjunto | 6,35 | 0,77 | 8,04 | 0,80 |
| R4. + correção de viés (escolhida em 2008–2019) | 6,78 | 0,83 | 8,08 | 0,81 |

- **R3 contra R1:** erro 4,7% menor no teste (IC 3,8% a 5,5%) e 1,1% menor na simulação (0,9% a 1,3%). Contra o tradicional, 23,0% menor no teste e 20,3% na simulação.
- **R4 piora:** 8,3% mais erro no teste e 9,5% em 2022–2026. O viés muda de sinal com a fase da economia (seção abaixo).
- Na simulação não há LightGBM com fatores; os fatores só existem no período do teste.

**Versões enxutas**, cada uma com a mesma margem calibrada:

| Versão | Erro médio, teste (%) | Erro médio, simulação (%) | Erro médio, pandemia 2020–21 (%) |
| --- | --- | --- | --- |
| Sistema completo (11 modelos no teste, 8 na simulação) | 6,35 | 8,04 | 22,4 |
| Só Chronos-2 em conjunto | 6,49 | 7,99 | 23,3 |
| ETS, Theta, ARIMA, Chronos-2 em conjunto e LightGBM | 6,45 | 8,01 | 22,4 |
| ETS, Theta, ARIMA e Chronos-2 em conjunto | 6,63 | 8,13 | 22,3 |
| Só estatísticos (ETS, Theta, ARIMA) | 6,98 | 8,51 | 22,4 |

O Chronos-2 em conjunto sozinho fica a 2% do sistema completo, mas é o pior na pandemia: a combinação protege nos choques.

**Decisão de estoque** (serviço-alvo 90%; custo do erro em % das vendas, média por série):

| Regra de pedido | Custo, teste | Meses sem falta, teste | Economia vs. tradicional, teste | Custo, simulação | Meses sem falta, simulação | Economia vs. tradicional, simulação |
| --- | --- | --- | --- | --- | --- | --- |
| Pedir a previsão central | 3,26 | 45% | −61% | 3,58 | 51% | −35% |
| Tradicional: repetir o ano anterior + margem histórica | 2,02 | 90% | — | 2,65 | 94% | — |
| Faixa dos próprios modelos | 1,83 | 94% | 9,5% (2,5 a 16,2) | 2,05 | 91% | 22,6% (19,7 a 25,9) |
| Margem igual para todas as séries | 1,80 | 90% | 10,6% (7,4 a 13,5) | 2,26 | 91% | 14,5% (12,3 a 16,6) |
| Margem calibrada pela incerteza de cada série | 1,69 | 91% | 16,4% (11,5 a 21,2) | 2,12 | 93% | 19,8% (16,8 a 23,1) |

- **O que se sustenta nos dois bancos:** pedir pelo quantil do nível de serviço, nunca pela previsão central; e uma margem proporcional à incerteza de cada série, que bate a margem igual para todas em 6,5% no teste e 6,2% na simulação.
- **O que depende do período:** calibrar a margem com os erros passados ganhou 7,7% da faixa crua dos modelos no teste, onde a faixa era larga demais, e perdeu 3,7% na simulação, onde a faixa já estava certa. Nem a média das duas nem uma regra condicional resolveram isso.
- Com isso, o ganho de 49% e de 15,5% medido antes (seção 9) valia para o teste; no conjunto dos dois bancos, o ganho robusto frente ao método tradicional é de 16% a 20%.

**O viés das previsões.** No longo prazo não há viés estável: a previsão do sistema fica acima do real em 51% dos meses de 2008 a 2026, fora a pandemia. Ele muda com a economia:

- anos de crescimento (2005–2010, 2024): acima do real em só 27% a 46% dos meses;
- recessão (2014–2016): acima em 71% a 91%;
- os 44% do teste vieram de 2024 (38%) e da inclusão do ingênuo na mediana (35%).

Testamos 9 formas de correção (global, por horizonte, série, atividade, mês do ano e combinações) com janelas de 12 e 36 meses. Nenhuma melhorou fora do período em que foi escolhida.

**Black Friday.** É a única distorção estrutural encontrada. No varejo total do Brasil, novembro passou de 0,995 vez outubro (2000–2009) para 1,065 (2016–2025), e dezembro caiu de 1,366 para 1,168 vez novembro. Os modelos, que aprendem a sazonalidade com o histórico longo, subestimam novembro (−2,0% no teste) e superestimam dezembro (+1,7%). Corrigir só a forma sazonal melhora esses dois meses (erro de novembro 6,65% → 6,34%) mas piora os demais; no total, o resultado ficou entre 1,7% pior e 1,4% melhor.

## 11. O que já foi publicado e o que testar depois

Os resultados batem com a literatura recente em quase tudo. O que este estudo acrescenta é a aplicação ao varejo brasileiro, a simulação de 21 anos e a camada de decisão de estoque.

| Achado deste estudo | O que a literatura diz |
| --- | --- |
| Chronos-2 em conjunto erra 6,1% menos que sozinho | O Chronos-2 foi desenhado para aprender com várias séries ao mesmo tempo (atenção em grupo) e lidera os benchmarks fev-bench e GIFT-Eval |
| Ajuste fino piorou o Chronos-2 em 4% a 11% | Ajuste fino raramente ajuda: mediana de 0,6% e perdas grandes em séries curtas, inclusive mensais |
| Mediana simples vence pesos aprendidos e empilhamento | O "enigma da combinação": média ou mediana simples costuma vencer métodos sofisticados, inclusive no varejo (M5) |
| LightGBM com fatores é o melhor modelo individual | Modelos de árvores dominaram a competição M5 de varejo |
| Google Trends não ajudou | Buscas raramente ajudam em agregados amplos; funcionam melhor para itens específicos e no curtíssimo prazo |
| Black Friday deslocou vendas de dezembro para novembro | FGV IBRE e ACSP identificam o mesmo deslocamento na PMC; a diferença dezembro–novembro caiu de 41% (2005) para 11,7% (2025) |
| Margem calibrada ajuda em um período e não em outro | Calibração estática supõe dados estáveis; a calibração adaptativa (conformal adaptativo) foi criada para dados que mudam |

**Testes que ainda podem mudar o resultado**, do mais promissor ao mais experimental:

1. **Margem adaptativa (conformal adaptativo):** ajusta a margem todo mês conforme os acertos recentes. Ataca o único ponto instável do sistema e usa só os dados que já temos.
2. **Hierarquias temporais:** prever mês, trimestre e ano e reconciliar. Melhora a precisão em dados mensais na literatura e deixa a previsão coerente com o orçamento anual.
3. **Tratamento próprio para novembro e dezembro:** prever o 4º trimestre e repartir entre os meses pela participação recente.
4. **Modelos pré-treinados mais novos** (TiRex-2, TimesFM 3.0, Toto 2.0) e Chronos-2 com grupos por atividade ou por estado.
5. **Dado por produto e loja** (por exemplo, a base pública M5 do Walmart, ou dados de uma empresa): verificar se "a margem vale mais que o modelo" se mantém onde a demanda é irregular e onde buscas e eventos podem render.
6. **IA de linguagem como revisora:** sinalizar previsões suspeitas antes do pedido. Evidência ainda mista.

## 12. Testes disruptivos: resultados

### Teste 1. Margem adaptativa

A margem que se corrige sozinha foi a regra de pedido mais robusta: em nenhum período ficou mais de 1,5% acima da melhor regra, contra até 8,3% da faixa dos modelos e 4,3% da margem calibrada fixa. Ela não é a mais barata em todos os períodos, mas é a única que nunca erra feio.

Como funciona: a cada mês observado, se faltou produto mais vezes do que o nível de serviço prometia, o nível da margem sobe; se faltou menos, desce (conformal adaptativo, de Gibbs e Candès). O passo de ajuste foi escolhido na simulação 2008–2019, que entra na coluna 2008–2026 da tabela abaixo; o teste e a simulação 2022–2026 ficam fora dessa escolha.

Quanto cada regra ficou acima da melhor regra de cada período (% do custo do estoque):

| Regra de pedido | Teste 2023–2025 (serviço 80% / 90%) | Simulação 2022–2026 (80% / 90%) | Simulação 2008–2026 (80% / 90%) | Pior caso |
| --- | --- | --- | --- | --- |
| Margem adaptativa | 0,7 / 0,4 | 0,0 / 0,0 | 0,3 / 1,5 | 1,5 |
| Margem calibrada fixa | 0,0 / 0,0 | 3,0 / 4,3 | 3,2 / 3,7 | 4,3 |
| Faixa dos modelos com ajuste adaptativo | 3,8 / 6,8 | 4,2 / 3,6 | 5,2 / 4,7 | 6,8 |
| Faixa dos próprios modelos | 4,2 / 8,3 | 2,8 / 2,8 | 0,0 / 0,0 | 8,3 |
| Margem com só os erros recentes (janela móvel) | 0,1 / 0,1 | 2,1 / 1,1 | 4,3 / 8,7 | 8,7 |

- Em 2022–2026 a margem adaptativa custou 4,2% menos que a calibrada fixa (IC 3,3% a 5,1%) e entregou 90,8% de meses sem falta para um alvo de 90%.
- No teste 2023–2025 empatou com a calibrada fixa (0,4% acima).
- Ajustar diretamente a faixa dos modelos não funcionou em nenhum período.
- Conclusão: o sistema passa a usar a margem adaptativa no lugar da calibrada fixa.

### Teste 5. Dados por produto e loja (Walmart, M5)

> Resultados da primeira rodada, só com a amostra original. A revisão de dezembro de 2026 ampliou o teste para itens intermitentes, de histórico curto e lançamentos e refez os números (seção 13); como o LightGBM e a calibração das margens passaram a usar todas as séries, os da amostra original mudaram pouco, e os arquivos `m5_*.csv` agora trazem os resultados por segmento.

No nível de produto, a conclusão principal se confirma com mais força: a forma de pedir pesa muito mais que o modelo. Com a margem pela incerteza, o pedido custou até 7% menos que o estoque de segurança clássico por produto (mediana de 3 modelos) e até 31% menos por departamento (Chronos-2 em conjunto). Já o melhor modelo erra só 5% menos que a média móvel por produto.

**Desenho.** 1.500 produtos-loja sorteados (50 por loja e categoria; 10 lojas em 3 estados) e as 70 séries loja × departamento, com vendas semanais de 2011 a 2016 da competição M5. Foram 38 datas de previsão a cada 2 semanas, de 1 a 4 semanas à frente; as 26 últimas (mai/2015 a mai/2016) avaliam e as 12 primeiras só calibram as margens. Os produtos vendem em mediana 3,7 unidades por semana e ficam 20% das semanas sem venda. O M5 não está entre os dados de treino do Chronos-2; ele aparece só na avaliação do fev-bench.

Erro de cada modelo em relação à média móvel de 8 semanas (abaixo de 1 = melhor):

| Modelo | Por produto | Por loja-departamento |
| --- | --- | --- |
| Média móvel de 8 semanas (referência) | 1,000 | 1,000 |
| Repetir a mesma semana do ano anterior | 1,439 | 1,602 |
| Métodos de demanda intermitente (mediana de ETS, Croston, ADIDA, IMAPA, TSB) | 0,981 | 0,944 |
| LightGBM | 0,977 | 0,865 |
| LightGBM com preço, eventos e SNAP | 0,967 | 0,834 |
| Chronos-2 em conjunto | 0,947 | 0,773 |
| Mediana de Chronos-2, LightGBM com preço e ETS | 0,951 | 0,801 |
| Mediana de 7 modelos (5 de demanda intermitente) | 0,975 | 0,942 |

Decisão de estoque, serviço-alvo 90% (custo do erro em % da venda semanal média de cada série):

| Regra de pedido | Custo, por produto | Economia vs. clássico, por produto | Custo, por departamento | Economia vs. clássico, por departamento |
| --- | --- | --- | --- | --- |
| Pedir a previsão central | 32,8 | −66% | 5,48 | −100% |
| Estoque de segurança clássico: média móvel + z × desvio | 19,8 | — | 2,74 | — |
| Média móvel + margem proporcional às vendas | 22,0 | −11% | 2,96 | −8% |
| Faixa do Chronos-2 em conjunto | 18,4 | 7,0% (5,2 a 8,8) | 1,97 | 28,0% (23,9 a 31,8) |
| Chronos-2 em conjunto + margem pela incerteza | 18,9 | 4,7% (2,9 a 6,6) | 1,89 | 30,9% (26,9 a 34,6) |
| 3 modelos (Chronos-2, LightGBM com preço, ETS) + margem pela incerteza | 18,4 | 7,4% (5,7 a 9,2) | 2,02 | 26,1% (23,0 a 28,7) |

- **A forma de pedir pesa mais que o modelo:** pedir a previsão central custou 66% a 100% mais que o estoque de segurança clássico.
- **A margem tem de acompanhar a incerteza de cada item:** proporcional ao volume de vendas, custou 8% a 11% mais que o clássico, que ao menos usa o desvio de cada item.
- **Preço, eventos e SNAP ajudam pouco:** melhoraram o LightGBM em 1,1% por produto (IC 0,7% a 1,4%) e 3,6% por departamento (1,2% a 6,3%). O preço foi a segunda variável mais importante do modelo, mas não mudou a decisão final.
- **Previsão em conjunto:** não melhorou o Chronos-2 neste nível (0,2% pior), ao contrário dos dados mensais do IBGE (6,1% melhor).
- **Muitos modelos fracos atrapalham:** a mediana de 7 modelos errou 3% (produto) a 22% (departamento) mais que o Chronos-2 sozinho. Por produto, vale combinar poucos modelos bons.
- **Margem adaptativa:** igual à fixa neste ano sem mudança de regime; não atrapalha.
- Os resultados se repetem nos níveis de serviço de 80% e 95%: por produto, os 3 modelos com margem economizam 8,2% e 6,7%; por departamento, o Chronos-2 com margem economiza 29,0% e 33,5%.


## 13. Revisão do artigo: teste em meses novos, referência operacional e incerteza

*Revisão de 11 de dezembro de 2026, em resposta a um parecer sobre a primeira versão do artigo.*

O parecer pediu oito ajustes, em ordem de prioridade: separar a descoberta da demonstração; testar o sistema em meses não usados em nenhuma escolha; comparar com uma referência operacional forte e dizer o que cada modelo exige; aprofundar a decisão de estoque; usar intervalos de confiança que respeitem a dependência entre séries e entre meses; ampliar o teste por produto; registrar a versão dos modelos pré-treinados; e enxugar o resumo. O artigo passou a se apresentar como estudo de previsão e de simulação de decisões de estoque com dados públicos agregados, e não como validação de implantação num varejista. Os ganhos de estoque são evidência de simulação, e não economia demonstrada numa operação real.

O que mudou nas conclusões:

- **A vantagem de precisão não se repetiu no total dos meses novos.** Em setembro e outubro de 2026, os modelos só erraram menos que repetir o ano anterior a 1 a 3 meses à frente (o sistema completo, 0,80); a 4 a 12 meses, todos erraram mais (1,04 a 1,42), numa desaceleração que nenhum previu.
- **A economia na decisão se manteve nos meses novos, com uma margem escolhida depois de ver o teste inicial:** o sistema completo com margem pela incerteza custou 14,4% menos que o método tradicional nos meses novos (IC 1,0% a 26,8%) e 8,2% menos que a referência operacional, um ETS com margem calibrada nos próprios erros (IC 2,7% a 13,5%).
- **A regra fixada antes das análises de decisão não se distinguiu do método tradicional:** a combinação dos 8 modelos pedindo no próprio quantil economizou 3,1% no teste (IC −5,2% a 11,2%) e 0,6% nos meses novos. O ganho vem da calibração das margens com erros passados, escolhida com o teste à vista, e que se manteve depois.
- **Com intervalos que respeitam a dependência, 12 das 19 comparações seguem significativas, contra 17 no estudo.** A vantagem do Chronos-2 sobre o ARIMA deixa de ser (IC 0,897 a 1,025); a da combinação e a do LightGBM com fatores sobre o ARIMA se mantêm.
- **Com prazo de entrega, a vantagem da margem pela incerteza cresce:** com 1 mês de prazo, o custo caiu 40% em relação ao método tradicional, desde que a margem seja calibrada na soma dos meses protegidos.
- **Por produto (M5), o ganho encolhe quando falta histórico.** Com a mesma regra do estudo com o IBGE (mediana de todos os modelos com margem pela incerteza), o custo ficou 6,3% abaixo do estoque de segurança clássico nos produtos estabelecidos e 5,2% nos intermitentes, mas só 1,2% nos de histórico curto e 2,9% nos lançamentos. A mediana de três modelos, que não foi fixada antes deste teste, deu um pouco mais e é exploratória.
- **O teste em meses novos não é um teste em tempo real.** Os alvos de setembro e outubro de 2026 não foram usados em nenhuma escolha, mas as previsões foram refeitas em dezembro de 2026, com a safra de outubro e com modelos que não existiam em todas as origens (o Chronos-2 foi lançado em outubro de 2025).

### Teste em meses novos: setembro e outubro de 2026

Tudo ficou congelado antes: hiperparâmetros do LightGBM, membros das combinações, regras de pedido e os pesos dos modelos pré-treinados, agora carregados pelo commit. Os modelos rodaram nas origens de agosto de 2025 a agosto de 2026, com o painel de 17/10/2026, e foram avaliados nos valores de setembro e outubro de 2026 da safra de 11/12/2026: são 3.933 previsões por modelo (23 por série). A origem de agosto de 2025, refeita, deu previsões idênticas às guardadas nos 13 modelos. É um teste temporal com alvos fora da seleção, e não o que um varejista teria em mãos em cada origem: as previsões foram feitas em dezembro de 2026, com dados já revisados (pouco) e com pré-treinados lançados depois de algumas origens. Por isso não deve ser lido como implantação em tempo real.

Erro de cada modelo em relação ao ingênuo sazonal (abaixo de 1 = melhor):

| Modelo | Meses novos, total | 1 a 3 meses | 4 a 12 meses | Teste 2022–2025 |
| --- | --- | --- | --- | --- |
| Ingênuo sazonal | 1,000 | 1,000 | 1,000 | 1,000 |
| Chronos-2 conjunto | 1,009 | 0,799 | 1,042 | 0,785 |
| Sistema completo (11 modelos) | 1,021 | 0,797 | 1,059 | 0,770 |
| Chronos-2 | 1,028 | 0,826 | 1,056 | 0,836 |
| LightGBM | 1,032 | 0,816 | 1,070 | 0,836 |
| ARIMA | 1,033 | 0,797 | 1,077 | 0,880 |
| Combinação dos 8 modelos | 1,038 | 0,834 | 1,070 | 0,806 |
| TimesFM 2.5 | 1,076 | 0,841 | 1,116 | 0,881 |
| LightGBM + fatores | 1,077 | 0,877 | 1,113 | 0,808 |
| Moirai 2.0 | 1,078 | 0,900 | 1,102 | 0,855 |
| ETS | 1,099 | 0,891 | 1,120 | 0,911 |
| LightGBM + fatores sel. | 1,099 | 0,886 | 1,136 | 0,805 |
| Theta | 1,172 | 0,894 | 1,223 | 0,946 |
| Chronos-Bolt M | 1,259 | 1,020 | 1,302 | 0,938 |
| Chronos-Bolt P | 1,386 | 1,192 | 1,417 | 0,960 |

- **Desaceleração:** a variação anual mediana das séries foi de 1,0% em setembro e −0,1% em outubro, com 47% e 51% das séries em queda. Os modelos superestimaram as vendas em 3,5% a 6,9%, contra 2,4% do ingênuo.
- **Fatores externos:** o LightGBM com fatores errou 4,3% mais que sem eles (IC 0,2% a 8,6%).
- **Combinações:** a dos 8 modelos empatou com o ARIMA (razão 1,005; IC 0,954 a 1,065); o sistema completo errou 1,7% menos que ela (IC 0,2% a 3,3%).
- **Revisões da PMC:** entre as safras de outubro e dezembro, só os quatro últimos meses do painel mudaram; agosto de 2026 foi revisado em 60% das séries, em média 0,14%. Entre os alvos do teste 2022–2025, 2,1% dos valores foram revisados.
- Com só dois meses-alvo, esses números refletem sobretudo o choque comum a esses meses.

### Decisão: regra pré-especificada, sistema completo e referência operacional

Custo do estoque em % das vendas e economia em relação ao método tradicional, nível de serviço de 90% (IC 95% por reamostragem das séries):

| Regra de pedido | Teste: custo | Teste: economia | Meses novos: custo | Meses novos: economia | Meses novos: sem falta |
| --- | --- | --- | --- | --- | --- |
| Tradicional: ingênuo sazonal + margem histórica | 2,02 | — | 2,66 | — | 90% |
| Referência operacional: ETS + margem dos próprios erros | 2,10 | −4,2% (−12,2 a 2,0) | 2,48 | 6,8% (−7,7 a 19,3) | 93% |
| Pré-especificada: combinação dos 8, no próprio quantil | 1,95 | 3,1% (−5,2 a 11,2) | 2,64 | 0,6% (−17,6 a 17,6) | 94% |
| Combinação dos 8 + margem pela incerteza | 1,80 | 10,9% (4,8 a 16,7) | 2,40 | 9,5% (−5,5 a 23,3) | 92% |
| Sistema completo + margem igual | 1,80 | 10,6% (7,4 a 13,5) | 2,28 | 14,0% (4,1 a 22,4) | 92% |
| Sistema completo + margem pela incerteza | 1,69 | 16,4% (11,5 a 21,2) | 2,27 | 14,4% (1,0 a 26,8) | 92% |
| Sistema completo, pedido na previsão central | 3,26 | −61,4% (−77,1 a −49,1) | 2,83 | −6,5% (−24,7 a 8,1) | 64% |

- **Referência operacional:** o ETS com margem calibrada nos próprios erros é o que um planejador faria com uma planilha ou um sistema de mercado básico. Custou 4,2% mais que o tradicional no teste e 6,8% menos nos meses novos, sem diferença significativa; na simulação ano a ano, economizou 6,3% (IC 2,5% a 9,8%). O sistema completo com margem pela incerteza custou 19,8% menos que ele no teste, 8,2% nos meses novos e 14,4% na simulação.
- **Por que a regra pré-especificada falhou:** a faixa da combinação é larga demais e leva a sobras (94% dos meses sem falta nos meses novos, para um alvo de 90%).

### Intervalos de confiança com dependência

Os intervalos do estudo reamostram as séries como se fossem independentes, mas séries da mesma atividade em estados diferentes sofrem os mesmos choques, e meses vizinhos também. A revisão refez as 19 comparações principais com seis outros esquemas: reamostrando as 12 atividades (todas as séries de uma atividade juntas), as 28 UFs, blocos de 12 origens no teste e de 3 anos na simulação, e as combinações (`r2_intervalos_dependencia.py`).

| Esquema de reamostragem | Largura mediana (estudo = 1) | Comparações significativas (de 19) |
| --- | --- | --- |
| séries (estudo) | 1,00 | 17 |
| atividades | 1,95 | 13 |
| UFs | 0,99 | 16 |
| blocos de origens | 1,01 | 15 |
| séries + blocos | 1,54 | 14 |
| atividades + blocos | 2,42 | 12 |
| UFs + blocos | 1,54 | 14 |

- **O choque comum vem mais da atividade que da região:** reamostrar UFs quase não muda os intervalos; reamostrar atividades os dobra.
- **Seguem significativos** com atividades e blocos: a combinação sobre o ARIMA (0,916; IC 0,866 a 0,981), o ganho dos fatores no LightGBM (0,967; IC 0,924 a 0,995) e a economia do sistema completo com margem pela incerteza no teste (16,4%; IC 3,2% a 25,0%).
- **Deixam de ser:** a vantagem do Chronos-2 e do Moirai 2.0 sobre o ARIMA, a do LightGBM com fatores sobre o Chronos-2, a economia do sistema completo pedindo no próprio quantil e a da combinação dos 8 com margem pela incerteza. A regra pré-especificada não é significativa em nenhum esquema (economia de −22,2% a 17,0% com atividades e blocos).

### Decisão com prazo de entrega

A decisão do estudo é de período único: pede-se para um mês, e a sobra não passa para o mês seguinte. A revisão acrescentou uma versão estilizada com revisão mensal, prazo de entrega de 0, 1 ou 2 meses, estoque que passa de um mês para o outro, pedidos em trânsito e falta atendida depois (`r4_prazo_entrega.py`). Cada pedido cobre o prazo mais um mês; o estoque inicial é o nível-alvo e os primeiros meses ficam fora do custo. Os custos de sobra e de falta seguem a proporção 1 para 9 (serviço de 90%), por falta de custos de empresa. A simulação cobre as 26 origens avaliadas do teste (jul/2023 a ago/2025).

| Prazo de entrega | Tradicional: custo | Referência operacional (ETS) | Combinação dos 8 + margem pela incerteza | Sistema completo + margem pela incerteza |
| --- | --- | --- | --- | --- |
| 0 meses | 2,15 | 14,5% (2,9 a 23,9) | 34,9% (27,2 a 41,6) | 38,6% (32,5 a 44,1) |
| 1 mês | 3,72 | 11,3% (−3,4 a 22,5) | 37,4% (30,6 a 43,7) | 40,0% (34,2 a 45,5) |
| 2 meses | 5,23 | 9,1% (−6,7 a 21,7) | 36,5% (29,3 a 43,0) | 39,8% (33,6 a 45,5) |

- **A soma das margens importa:** somar as margens mensais como se os erros dos meses fossem independentes deixou faltar em 13% dos meses com 1 mês de prazo; somar os quantis, como se fossem totalmente dependentes, sobrou estoque (94% dos meses sem falta). Calibrar a margem direto nos erros passados da soma acerta o serviço.
- **Por que as economias crescem:** cada pedido cobre só os próximos 1 a 3 meses, em que os modelos erram muito menos que o ingênuo; o custo de período único mistura horizontes de 1 a 12 meses.
- Valores em % das vendas do período; economia em relação ao método tradicional, com IC 95% por reamostragem das séries.

### Requisitos práticos de cada modelo

Tempo e memória medidos no teste em meses novos, numa máquina de 2 núcleos sem GPU (`codigo/mede.py`). O custo usa o preço de uma máquina de nuvem sob demanda (AWS Fargate: US$ 0,000011244 por vCPU-segundo e US$ 0,000001235 por GB-segundo) e escala linearmente o tempo das 171 séries para 100 mil.

| Modelo | Dados exigidos | Tempo por origem (s) | Memória máxima (GB) | Custo para 100 mil séries (US$) | Licença |
| --- | --- | --- | --- | --- | --- |
| Estatísticos (ingênuo, ETS, Theta, ARIMA) | histórico de cada série | 39,2 | 0,34 | 0,50 | Apache 2.0 |
| LightGBM | histórico de todas as séries | 10,4 | 1,85 | 0,12 | MIT |
| LightGBM + fatores | histórico + 29 fatores externos com data de divulgação | 14,3 | 2,45 | 0,18 | MIT |
| LightGBM + fatores selecionados | histórico + fatores de economia, clima e calendário | 13,3 | 2,32 | 0,16 | MIT |
| Chronos-Bolt Small | histórico de cada série | 1,8 | 1,33 | 0,02 | Apache 2.0 |
| Chronos-Bolt Base | histórico de cada série | 5,0 | 2,18 | 0,07 | Apache 2.0 |
| TimesFM 2.5 | histórico de cada série | 56,1 | 2,48 | 0,82 | Apache 2.0 |
| Moirai 2.0 | histórico de cada série | 1,7 | 0,51 | 0,01 | CC BY-NC 4.0 (só uso não comercial) |
| Chronos-2 | histórico de cada série | 5,3 | 1,59 | 0,07 | Apache 2.0 |
| Chronos-2 conjunto | histórico de todas as séries, previstas juntas | 6,1 | 1,65 | 0,08 | Apache 2.0 |

- **O custo de computação é irrelevante** diante do custo do estoque: menos de US$ 1 por rodada para 100 mil séries em qualquer modelo. Pesam mais a coleta mensal dos fatores externos, o ambiente separado do Moirai e a licença: o Moirai 2.0 não pode ser usado comercialmente.

### Versão dos modelos pré-treinados

Os pesos agora são carregados pelo commit do repositório no Hugging Face (`REVISOES` em `codigo/comum.py`). Em todos, o commit é o mesmo que as execuções do estudo usaram (`r5_pesos.csv`):

| Repositório | Commit | Criado em | Última alteração | Licença |
| --- | --- | --- | --- | --- |
| `amazon/chronos-bolt-small` | `772f3d25d38a` | 2024-11-25 | 2025-11-21 | Apache 2.0 |
| `amazon/chronos-bolt-base` | `5d9f166d69f4` | 2024-11-25 | 2025-11-21 | Apache 2.0 |
| `amazon/chronos-2` | `29ec3766d36d` | 2025-10-30 | 2026-06-05 | Apache 2.0 |
| `google/timesfm-2.5-200m-pytorch` | `1d952420fba8` | 2025-09-02 | 2025-10-02 | Apache 2.0 |
| `Salesforce/moirai-2.0-R-small` | `30f43ff08c84` | 2025-08-06 | 2026-01-29 | CC BY-NC 4.0 (só uso não comercial) |

- **Contaminação:** nenhum dos corpora documentados inclui a PMC, mas não dá para descartar que séries públicas do IBGE tenham entrado no treino. Os mais expostos são os alvos do teste 2022–2025 nos modelos lançados depois (Moirai 2.0, TimesFM 2.5 e Chronos-2, de agosto a outubro de 2025). Os meses novos foram divulgados depois da última alteração de todos os pesos e não podem ter sido vistos. O M5, em que o único pré-treinado usado foi o Chronos-2, está entre os dados de avaliação da família Chronos e fora do seu treino.

### Teste por produto ampliado (M5)

À amostra original de 1.500 produtos-loja estabelecidos somaram-se três segmentos (`o1_m5_prepara.py`, `m5_segmentos.csv`): 1.000 intermitentes (intervalo médio entre vendas de 1,32 semana ou mais no ano anterior ao teste, sorteados de 8.593), 1.000 de histórico curto (primeira venda de 13 a 52 semanas antes da avaliação, sorteados de 2.091) e todos os 629 lançamentos (primeira venda menos de 13 semanas antes da avaliação ou durante ela). Uma série só entra numa origem quando tem 13 semanas de vendas, então as primeiras semanas de um lançamento ficam fora do teste. O LightGBM é treinado com todas as séries e as margens são calibradas com todos os produtos juntos, por isso os números da amostra original mudam um pouco em relação à primeira versão.

Erro em relação à média móvel de 8 semanas (abaixo de 1 = melhor):

| Modelo | Estabelecidos | Intermitentes | Histórico curto | Lançamentos | Loja × departamento |
| --- | --- | --- | --- | --- | --- |
| Séries avaliadas | 1.500 | 1.000 | 1.000 | 629 | 70 |
| Repetir a semana do ano anterior | 1,439 | 1,378 | 1,453 | — | 1,602 |
| ETS e métodos de demanda intermitente (mediana) | 0,981 | 0,988 | 0,982 | 0,978 | 0,944 |
| LightGBM | 0,977 | 0,989 | 0,975 | 0,971 | 0,880 |
| LightGBM com preço, eventos e SNAP | 0,966 | 0,975 | 0,967 | 0,965 | 0,841 |
| Chronos-2 série a série | 0,944 | — | — | — | 0,778 |
| Chronos-2 em conjunto | 0,946 | 0,935 | 0,970 | 0,963 | 0,777 |
| Mediana de Chronos-2, LightGBM com preço e ETS¹ | 0,950 | 0,952 | 0,961 | 0,953 | 0,807 |
| Mediana dos sete modelos (sistema) | 0,975 | 0,980 | 0,976 | 0,972 | 0,943 |

¹ Combinação não fixada antes deste teste; resultado exploratório.

Decisão de estoque, serviço de 90%: economia contra o estoque de segurança clássico (IC 95%):

| Regra de pedido | Estabelecidos | Intermitentes | Histórico curto | Lançamentos | Loja × departamento |
| --- | --- | --- | --- | --- | --- |
| Estoque de segurança clássico: custo (% da venda semanal média) | 19,8 | 25,4 | 20,3 | 17,8 | 2,7 |
| Pedir a previsão central | −65,8% (−70,7 a −60,8) | −61,3% (−65,0 a −57,7) | −70,9% (−74,1 a −67,6) | −76,1% (−81,6 a −70,7) | −100,3% (−111,1 a −90,5) |
| Média móvel + margem proporcional às vendas | −14,2% (−15,3 a −13,1) | −6,7% (−7,6 a −5,8) | −10,1% (−11,3 a −9,0) | −13,1% (−15,2 a −11,0) | −7,8% (−11,9 a −3,7) |
| Quantil do Chronos-2 em conjunto | 6,8% (5,1 a 8,7) | 5,2% (3,7 a 6,6) | 0,9% (0,1 a 1,8) | 3,7% (2,0 a 5,7) | 27,8% (23,5 a 31,6) |
| Chronos-2 em conjunto + margem pela incerteza | 4,3% (2,5 a 6,3) | 3,3% (1,8 a 4,7) | −1,8% (−2,8 a −0,8) | 0,3% (−1,8 a 2,5) | 30,5% (26,5 a 34,3) |
| Mediana de todos os modelos + margem pela incerteza | 6,3% (4,6 a 8,1) | 5,2% (3,9 a 6,5) | 1,2% (0,4 a 2,1) | 2,9% (1,4 a 4,8) | 11,4% (5,9 a 16,3) |
| 3 modelos + margem pela incerteza¹ | 7,1% (5,4 a 8,9) | 5,6% (4,3 a 6,9) | 1,4% (0,5 a 2,3) | 3,0% (1,2 a 5,1) | 25,9% (22,7 a 28,8) |
| 3 modelos + margem adaptativa¹ | 7,1% (5,4 a 9,0) | 5,6% (4,3 a 7,0) | 1,4% (0,5 a 2,3) | 3,1% (1,3 a 5,1) | 25,9% (22,7 a 28,8) |
| Semanas sem falta: clássico | 88% | 88% | 87% | 86% | 88% |
| Semanas sem falta: mediana de todos os modelos + margem | 90% | 90% | 90% | 90% | 90% |

¹ Combinação não fixada antes deste teste; resultado exploratório.

- **Previsão:** o Chronos-2 em conjunto errou de 3,0% (histórico curto) a 6,5% (intermitentes) menos que a média móvel, e 22,3% por loja e departamento. Prever em conjunto não melhorou o Chronos-2, e a mediana de sete modelos atrapalhou; a de três modelos bons foi a melhor nos produtos de histórico curto e nos lançamentos, mas é exploratória.
- **Decisão:** pedir a previsão central custou de 61% a 76% mais que o clássico. O clássico ficou abaixo do serviço-alvo em todos os segmentos (86% a 88% das semanas sem falta); as margens calibradas ficaram perto do alvo também nos segmentos novos.
- **Outros níveis de serviço:** a 80% e 95%, a mediana de todos os modelos com margem economizou 7,0% e 5,4% nos estabelecidos, 6,2% e 5,1% nos intermitentes, 4,3% e 1,8% nos lançamentos e 3,3% e −0,7% nos de histórico curto. A margem adaptativa praticamente não mudou o resultado.

### Correções

- **Início das séries:** as 171 séries não começam todas em janeiro de 2000; começam em jan/2000 (93), 2003 (4), 2004 (48) ou 2011 (26), conforme a atividade e a UF. Os textos foram corrigidos; os resultados não mudam.
- **Estoque de segurança clássico no M5:** a primeira versão do artigo o descrevia como média móvel mais z vezes o desvio-padrão dos erros; o código usa o desvio-padrão da venda semanal nas 52 semanas até a data da previsão. O texto foi corrigido; os números não mudam.
- **Moirai 2.0:** o pacote `uni2ts` depende de uma versão de `antlr4-python3-runtime` que só existe como código-fonte; o ambiente separado segue `requirements-moirai.txt` com `pip` comum (veja [como reproduzir](como_reproduzir.md)).

## 14. Dados, método e fontes

- **Dados:** 171 séries mensais do volume de vendas do varejo (PMC/IBGE, índice sem ajuste sazonal), do início de cada série (jan/2000 em 93 delas; 2003, 2004 ou 2011 nas demais) até ago/2026: 11 atividades no Brasil e em 12 estados, mais o varejo total no Brasil e em 27 UFs.
- **Fatores externos:** 29 variáveis mensais de economia, política, calendário, mercado mundial e clima, usadas só com valores disponíveis na data de cada previsão.
- **Teste principal:** 38 datas de previsão (jul/2022–ago/2025), de 1 a 12 meses à frente; ajuste de parâmetros feito só em 2016–2019.
- **Simulação ano a ano:** previsão feita em cada dezembro de 2004 a 2025 para os 12 meses seguintes, sempre só com dados até aquela data.
- **Medidas:** erro percentual absoluto médio (MAPE), erro relativo ao ingênuo sazonal (MASE relativo, média geométrica), cobertura da faixa de 80%, intervalos de confiança por bootstrap das séries.
- **Ressalva:** os modelos pré-treinados podem ter visto parte destes dados no seu treino. Nos alvos de 2026, posteriores ao lançamento de todos eles, todos os modelos ficaram mais perto do ingênuo, mas a ordem se manteve: erro relativo de 0,89 da combinação e do LightGBM com fatores, 0,92 do Chronos-2, 0,94 do ARIMA e 0,98 do ETS (em 2022–2025: 0,80, 0,80, 0,83, 0,87 e 0,91).
- **Escolhas feitas com o teste à vista:** os componentes do sistema (seção 10) foram escolhidos depois dos testes da seção 9, no mesmo período; a simulação ano a ano e os dados do Walmart servem de checagem fora dele. Os hiperparâmetros do LightGBM, escolhidos em 2016–2019, também foram usados nas previsões da simulação feitas antes de 2016.
- **Pandemia no histórico:** todos os modelos recebem o histórico bruto, com a pandemia. Com a pandemia imputada, o ETS erra 7,7% em vez de 8,1% (em vestuário, 6,4% em vez de 9,7%); os pré-treinados não precisam desse tratamento.
- **Walmart:** a amostra exige venda no último ano (itens ainda ativos) e o LightGBM com preço usa o preço planejado da semana-alvo.

Fontes: [IBGE – Pesquisa Mensal de Comércio (SIDRA, tabelas 8880 e 8882)](https://sidra.ibge.gov.br/pesquisa/pmc/tabelas) · [código, dados e resultados (GitHub)](https://github.com/kevinlimaeng20/ia-previsao-demanda-varejo) · [versão anterior da parte de modelos e fatores externos (Zenodo)](https://doi.org/10.5281/zenodo.23500176) · [dados M5 do Walmart (cópia pública da Nixtla)](https://github.com/Nixtla/m5-forecasts)

Para refazer cada número, veja [como reproduzir](como_reproduzir.md).
