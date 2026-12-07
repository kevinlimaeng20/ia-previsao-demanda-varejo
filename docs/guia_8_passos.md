# Guia: previsão de demanda com IA em 8 passos

*Francisco Kevin Lima Alves (Independent Researcher, Brazil) · versão de 7 de dezembro de 2026*

Este guia é para empresas que decidem toda semana ou todo mês quanto comprar, produzir ou estocar. Ele resume o método que funcionou em dois testes: 171 séries mensais de vendas do varejo brasileiro (IBGE, 2000–2026), avaliadas em 2023–2025 e numa simulação de 21 anos; e 1.500 pares de produto e loja do Walmart, mais 70 totais por departamento (dados semanais públicos da competição M5, 2011–2016). Seguindo os 8 passos, o custo de errar o estoque caiu 16% a 20% no varejo brasileiro e, no Walmart, até 7% por produto e até 31% por departamento, frente aos métodos tradicionais.

## Antes de começar

**O que você precisa:**

- histórico mensal ou semanal de vendas por item (produto, loja ou região): o ideal são 5 anos ou mais, e o mínimo, 3;
- um computador comum: o exemplo do fim do guia roda sem placa de vídeo;
- Python e alguém que rode o processo uma vez por mês (ou por semana).

**O que cada parte rende** (medido no estudo, nível de serviço de 90%):

| Mudança | Ganho medido |
| --- | --- |
| Trocar "repetir o ano anterior" por uma combinação de modelos com IA (dados mensais) | erro 20% a 23% menor |
| Trocar a média móvel pelo Chronos-2 (dados semanais do Walmart) | erro 5% menor por produto e 23% menor por departamento |
| Pedir pelo nível de serviço, e não pela previsão central | pedir a previsão central custou 35% a 100% mais que o método tradicional |
| Margem proporcional à incerteza de cada item, e não igual para todos ou proporcional às vendas | custo 6% a 15% menor |
| Método do guia contra o método tradicional | custo do estoque 16% a 20% menor (mensal); até 7% menor por produto e até 31% menor por departamento (semanal) |

## Passo 1. Organize o histórico

- Uma linha por item e por mês (ou por semana), com a data no início do período. Período sem venda é zero; período sem informação fica vazio.
- Marque os meses atípicos (pandemia, greve, falta de produto), mas não os apague: apagar outliers do histórico piorou as previsões no estudo.
- Prefira prever no nível mais agregado que a decisão permitir. Totais erram menos que partes: 4% no Brasil contra 7% nos estados; no Walmart, o Chronos-2 errou 8% das vendas por departamento e 61% por produto.

## Passo 2. Crie a referência e meça a dificuldade

- A referência, em dados mensais, é repetir o mesmo mês do ano anterior. Em dados semanais por produto, use a média das últimas 8 semanas: no Walmart, repetir o ano anterior errou 44% a 60% mais que ela. Qualquer método que não vença a referência no teste do passo 7 não deve ser usado.
- Meça o ruído do histórico de cada item, isto é, o quanto ele oscila fora da tendência e da sazonalidade. No estudo, os itens mais estáveis erraram 3% e os mais ruidosos, 12%. Concentre a revisão humana nos ruidosos.

## Passo 3. Gere previsões com modelos de famílias diferentes

- **Mínimo:** o Chronos-2, modelo pré-treinado aberto, prevendo todos os itens em conjunto, sem nenhum treino. Nos dados mensais, ficou a até 2% do sistema completo; nos semanais do Walmart, foi o modelo mais preciso, por produto e por departamento.
- **Recomendado:** somar o ETS (biblioteca statsforecast) e, nos dados mensais, também Theta e ARIMA. Os estatísticos protegem nos choques: na pandemia, o Chronos-2 sozinho foi o que mais errou. Nos totais semanais por departamento do Walmart, porém, o Chronos-2 sozinho venceu qualquer combinação: compare as duas opções no passo 7.
- **Combine poucos modelos bons:** juntar muitos piorou. No Walmart, a mediana de 7 modelos, 4 deles próprios para demanda intermitente (Croston, ADIDA, IMAPA e TSB), errou 3% mais por produto e 22% mais por departamento que o Chronos-2 sozinho. Por produto, a mediana de só 3 (Chronos-2, LightGBM com preço e ETS) deu o pedido mais barato a 90%.
- **Se houver muitos itens e tempo:** somar um LightGBM treinado com todos os itens juntos e com o que se sabe de antemão: preço planejado, calendário de eventos e, em dados mensais, 4 a 6 fatores econômicos (desemprego, confiança do consumidor, inadimplência, crédito, renda). Nos dados mensais, foi o modelo que mais melhorou a combinação; no Walmart, preço, eventos e dias de pagamento do auxílio-alimentação reduziram o erro do LightGBM em 1% (por produto) a 4% (por departamento).
- Todo modelo precisa entregar uma faixa, além do número central: os quantis de 10%, 50% e 90%.

## Passo 4. Combine pela mediana

Use a mediana de cada quantil entre poucos modelos bons. No estudo, nada mais sofisticado venceu a mediana: pesos aprendidos, escolher o melhor modelo de cada item pelo passado e modelos que aprendem a combinar ficaram iguais ou piores.

## Passo 5. Não corrija o viés automaticamente

- O viés muda de sinal com a economia: os modelos ficam abaixo do real em anos de crescimento e acima em recessões. Corrigir pelos erros recentes piorou a previsão em até 11%.
- A exceção é novembro e dezembro. A Black Friday levou vendas de dezembro para novembro, e os modelos ainda subestimam novembro e superestimam dezembro. Revise esses dois meses à mão.

## Passo 6. Transforme a previsão em pedido

1. **Defina o nível de serviço** de cada item ou categoria: custo de faltar ÷ (custo de faltar + custo de sobrar). Se faltar uma unidade custa R$ 9 de margem perdida e sobrar custa R$ 1 de estoque parado, o nível é 9 ÷ 10 = 90%.
2. **Calcule a incerteza** de cada previsão: q90 − q10, em unidades, com um piso pequeno para nunca ser zero.
3. **Peça:** previsão + k × incerteza, em que k vem do teste do passo 7.

Nunca peça a previsão central quando faltar custa mais que sobrar. E nunca use uma margem igual para todos os itens, nem proporcional às vendas: ela sobra nos itens estáveis e falta nos voláteis. No Walmart, por produto, a margem proporcional às vendas custou cerca de 10% mais que o estoque de segurança clássico, que ao menos usa o desvio de cada item; com a mesma previsão, a margem pela incerteza custou 6,5% menos que ele.

## Passo 7. Teste no passado antes de usar

1. Refaça as previsões em 12 a 24 datas passadas, usando em cada data só os dados que existiam nela, e compare com o que aconteceu.
2. Calcule k: o quantil, no nível de serviço escolhido, de (real − previsão) ÷ incerteza.
3. Mantenha k atualizado com a **margem adaptativa**. Todo mês, quando as vendas fecharem, veja em que fração dos itens faltou produto (vendas acima do pedido) e ajuste o nível usado para calcular k: nível novo = nível + 0,02 × (fração que faltou − (1 − serviço)), sempre entre 50% e 99,5%. Se faltou mais do que o prometido, a margem cresce; se faltou menos, encolhe. Nas 171 séries mensais, essa regra nunca ficou mais de 1,5% atrás da melhor nos três períodos testados; a faixa crua dos modelos chegou a ficar 8% atrás. No Walmart, empatou com a margem fixa.
4. Aprove o sistema só se ele errar menos que a referência do passo 2, custar menos que o método atual da empresa e acertar a cobertura perto do alvo (por exemplo, 90% ± 3 pontos). Se a empresa ainda não tem método, compare com o estoque de segurança clássico: média móvel + z × desvio-padrão das vendas.

## Passo 8. Rotina mensal

- Atualize os dados e rode o processo. Com algumas centenas de itens, leva de minutos a uma hora em um computador comum.
- Atualize k todo mês com a margem adaptativa e confira a cobertura do último ano.
- Revise à mão os itens de faixa mais larga, os meses de Black Friday e Natal e qualquer choque conhecido (greve, mudança de imposto, ruptura de fornecedor).
- Em choque econômico, nenhum modelo antecipa a virada: mantenha os modelos estatísticos na combinação e alargue a margem.
- A cada 6 a 12 meses, refaça o teste do passo 7.

## O que não valeu o esforço

Estes caminhos não reduziram o erro no estudo. Os cinco primeiros foram testados com as séries mensais; os dois últimos, com os dados do Walmart:

- ajuste fino do modelo pré-treinado (piorou de 4% a 11%);
- 16 indicadores rápidos do Banco Central e do Ipeadata (piorou 3%);
- Google Trends e calendário de eventos (sem ganho);
- apagar outliers do histórico e corrigir o viés (pioraram);
- pesos aprendidos, modelos que aprendem a combinar e alarme de virada da economia;
- pôr na combinação muitos métodos para demanda intermitente (piorou 3% a 22%);
- prever os itens em conjunto no Chronos-2, em vez de um a um (empatou: use o que for mais prático).

Nos dados do Walmart, preço e eventos melhoraram o LightGBM, mas não mudaram o custo do estoque do sistema completo. Buscas na internet não foram testadas por produto: teste antes de adotar.

## Exemplo mínimo em Python

O exemplo está em [`exemplos/previsao_e_pedido.py`](../exemplos/previsao_e_pedido.py). Instale `pip install statsforecast chronos-forecasting torch pandas` e rode `python exemplos/previsao_e_pedido.py vendas.csv 0.9`. O arquivo de entrada tem as colunas item, data e vendas; a saída traz, para os próximos 12 meses de cada item, a previsão, a faixa e a quantidade a pedir.

O teste do passo 7 (12 datas passadas) já está dentro do exemplo, na função que calcula k. O exemplo calcula k uma vez; para a margem adaptativa, guarde o nível de cada mês, ajuste-o como no passo 7 e passe-o a `calibra` no lugar do nível de serviço. O exemplo é para dados mensais e funciona também com itens de venda irregular (muitos meses zerados). Com 7 itens, o processo completo levou cerca de 3 minutos em um computador de 2 núcleos.

## Fontes

- [Relatório completo do estudo](relatorio_do_estudo.md) e [código, dados e resultados](https://github.com/kevinlimaeng20/ia-previsao-demanda-varejo)
- [IBGE – Pesquisa Mensal de Comércio (SIDRA)](https://sidra.ibge.gov.br/pesquisa/pmc/tabelas)
- [Dados da competição M5 do Walmart (cópia pública da Nixtla)](https://github.com/Nixtla/m5-forecasts)
- [Chronos-2: From Univariate to Universal Forecasting (arXiv)](https://arxiv.org/abs/2510.15821)
- [Adaptive Conformal Inference Under Distribution Shift (arXiv)](https://arxiv.org/abs/2106.00170)
- [Forecast combinations: an over 50-year review (arXiv)](https://arxiv.org/abs/2205.04216)
- [FGV IBRE – Efeitos da Black Friday na sazonalidade do varejo brasileiro](https://blogdoibre.fgv.br/posts/efeitos-da-black-friday-na-sazonalidade-do-varejo-brasileiro)
