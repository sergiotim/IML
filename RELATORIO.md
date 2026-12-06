# Relatório: óbito durante a internação no SUS do Tocantins

Trabalho prático de Machine Learning · Hugo, Sérgio e Weversson

Os números deste relatório saem dos notebooks da pasta [`notebooks/`](notebooks/). Cada seção indica de qual.

**Em resumo:** com o que está registrado para a admissão, uma floresta aleatória sinaliza 83,0% dos óbitos de 2025, ao custo de alertar 26,0% dos pacientes. A maior ressalva é que a variável mais importante, o procedimento solicitado, pode ter sido preenchida depois da entrada.

## 1. Problema e pergunta preditiva

**Pergunta:** no momento em que um adulto é internado pelo SUS no Tocantins, dá para estimar o risco de ele morrer naquela internação?

É uma classificação binária. O alvo é a coluna `MORTE` (1 = óbito, 0 = não). A previsão é feita **na admissão**, então o modelo só pode usar o que já se sabe quando o paciente entra. Essa restrição foi a parte mais difícil do trabalho e é o assunto da seção 5.

O uso imaginado é um alerta que chama a atenção da equipe para os pacientes de maior risco. É um exercício acadêmico, não uma ferramenta clínica.

**Métrica principal: PR-AUC**, a área sob a curva de precisão e recall. *Recall* é a parte dos óbitos que o modelo sinaliza; *precisão* é a parte dos sinalizados que de fato morreu. Como só 5,34% das internações terminam em óbito, a acurácia engana: um modelo que responde "ninguém morre" acerta quase 95% e não serve para nada. No PR-AUC, um modelo que não aprendeu nada fica em 0,053 (a própria taxa de óbito), e o perfeito, em 1. Chamamos esse 0,053 de **piso**.

Também mostramos o ROC-AUC (a chance de o modelo dar risco maior a quem morreu do que a quem sobreviveu; o acaso dá 0,5) e o Brier (o erro da probabilidade prevista; quanto menor, melhor).

## 2. Dados e recorte

*Notebook [00](notebooks/00_download.ipynb).*

Usamos o SIH-RD, os dados reduzidos do Sistema de Informações Hospitalares do SUS. A origem é o DATASUS, e baixamos a versão em Parquet do projeto [healthbr-data](https://huggingface.co/datasets/SidneyBissoli/sih-rd). Cada linha é uma **AIH** (Autorização de Internação Hospitalar), o documento com que o hospital cobra a internação do SUS. É um dado de cobrança, não um prontuário, e isso explica boa parte dos problemas que encontramos.

- **Uma UF só, o Tocantins:** cabe em um computador comum sem amostragem e tem óbitos suficientes.
- **2023 a 2025:** 113 colunas comuns a todos os meses e fora do pico da COVID.
- **Treino = 2023 e 2024; teste = 2025.** A divisão no tempo imita o uso real: aprender com o passado e prever o futuro. O teste foi salvo em arquivo separado, e dele só vimos contagens de linhas antes da avaliação final.

| Etapa | AIHs no treino | Óbitos | Taxa de óbito | AIHs no teste |
| --- | ---: | ---: | ---: | ---: |
| Todas as AIHs | 202.198 | 6.817 | 3,37% | 108.816 |
| Sem longa permanência | 202.185 | 6.816 | 3,37% | 108.815 |
| Só adultos (18 anos ou mais) | 162.020 | 6.391 | 3,94% | 87.979 |
| Sem leito obstétrico | 129.464 | 6.367 | 4,92% | 67.889 |
| Sem procedimento obstétrico | 119.091 | 6.354 | 5,34% | 65.545 |
| Sem doação de órgãos | **118.925** | **6.354** | **5,34%** | **64.216** |

O recorte mantém 58,8% das AIHs e 93,2% dos óbitos do treino. Os dois últimos filtros não estavam no plano:

- **Procedimento obstétrico.** Queríamos tirar os partos, que quase não têm óbito e deixariam o problema artificialmente fácil. Filtrar só pelo leito não bastou: sobraram 10.373 AIHs com 13 óbitos, porque alguns hospitais registram parto em leito cirúrgico ou clínico. Um único hospital tinha 7.356 delas.
- **Doação de órgãos.** Encontramos 166 AIHs abertas em nome de doadores já falecidos, todas com `MORTE` = 0. Não há paciente em risco nelas.

Em 2025 o filtro de doação tira 1.329 AIHs, contra 166 nos dois anos de treino. Para não abrir o teste antes da hora, só investigamos isso depois da avaliação (seção 8).

**A divisão usa a competência** (o mês em que a AIH foi processada), não a data da internação. Por isso 7.332 AIHs do treino (6,2%) são de internações de 2022, e o teste deve conter internações do fim de 2024. Nenhum número de AIH do treino reaparece no teste.

## 3. Exploração

*Notebook [01](notebooks/01_exploracao.ipynb), só com o treino.*

### O que tem

A taxa de óbito é estável: 5,27% em 2023 e 5,41% em 2024 ([gráfico por mês](figuras/obito_por_mes.png)).

**Idade** é o sinal mais claro. O óbito vai de 1,3% entre 18 e 29 anos a 22,6% a partir dos 90. Quem tem 60 anos ou mais soma 36,6% das AIHs e 70,6% dos óbitos.

![Taxa de óbito por faixa etária](figuras/obito_por_faixa_etaria.png)

**Caráter da internação** também separa muito: 0,52% de óbito nas eletivas e 6,78% nas urgências.

**Diagnóstico**, pelo capítulo da CID-10 (Classificação Internacional de Doenças): doenças respiratórias têm a maior taxa, 15,6% ([gráfico por capítulo](figuras/obito_por_capitulo_cid.png)).

**Hospital**, identificado pelo CNES (Cadastro Nacional de Estabelecimentos de Saúde): são 48, e os três maiores concentram 52,3% das AIHs e 74,1% dos óbitos. Taxa alta não quer dizer hospital ruim: em geral são os que recebem os casos graves ([gráfico por hospital](figuras/obito_por_hospital.png)).

**Cuidado com a diferença bruta.** Homens morrem mais que mulheres (5,75% contra 4,89%), mas eles têm menos internações eletivas e são dois anos mais velhos, em média. Comparando com a mesma mistura de idade e caráter, a diferença some: 5,34% e 5,37%. Já quem interna fora do município onde mora continua com taxa maior depois do mesmo ajuste (6,20% contra 4,59%).

### O que falta

- **Vazios:** nenhum nas colunas que usamos. O único "sem informação" é o de raça/cor, em 330 AIHs (0,28%).
- **Dados clínicos:** não há sinais vitais, exames nem gravidade na chegada. É a maior limitação da base para esta pergunta.
- **Colunas sem conteúdo:** 40 das 112 são constantes. O plano excluía `CID_MORTE` por vazamento, mas ela vale `0000` em todas as linhas, até nos óbitos.
- **Identificador de paciente:** não existe. Para reconhecer a mesma pessoa, usamos uma chave aproximada (hospital, nascimento, sexo, CEP e município).

### O que é estranho

- **A linha é uma AIH, não uma internação.** O hospital pode fechar uma AIH e abrir outra com o paciente ainda internado. Pela chave aproximada, 7.144 AIHs (6,0%) são continuação de outra. Das 8.537 fechadas com o paciente internado, todas com `MORTE` = 0, 619 foram seguidas de óbito na AIH seguinte. Não juntamos as linhas, porque a chave pode errar. O alvo, a rigor, é "óbito registrado nesta AIH".
- **Transferências:** 6.719 AIHs (5,6%) terminam em transferência, e não sabemos o que aconteceu depois.
- **O procedimento solicitado é quase sempre igual ao realizado:** 99,03% das AIHs. Isso virou o centro da seção 5.
- **Mudança de registro:** os códigos de acidente de trânsito e de lesão em `CAR_INT` caem de 2,35% das AIHs em 2023 para 0,11% em 2024. Um hospital, que tinha 94% desses casos, passou a registrá-los como urgência.

## 4. Preparação

*Notebook [02](notebooks/02_preparacao.ipynb); funções em [`src/preparo.py`](src/preparo.py).*

Tudo que aprende com os dados (mediana, escala, categorias raras, taxas) fica dentro de um `Pipeline` e é ajustado só na parte de treino de cada fold. Assim, a parte de validação nunca influencia o preparo.

| O quê | Tratamento | Por quê |
| --- | --- | --- |
| **Ausentes:** raça/cor | "Sem informação" vira uma categoria | Usar a categoria mais comum inventaria um dado |
| **Ausentes:** idade | Mediana, se faltar | Não falta no treino; é proteção para dados novos |
| **Extremos:** idade | Mantidos | Só 2 AIHs passam do limite de Tukey (112 anos), e a maior idade, 126, provável erro de cadastro, ainda quer dizer "muito idoso" |
| **Escala** | `StandardScaler` na idade, só na regressão logística | A regularização depende da unidade de medida; árvores só procuram pontos de corte |
| **Forma:** idade | Sem transformação | Já é quase simétrica (0,18); o log a deixaria mais torta (-0,49) |
| **Mês e dia da semana** | Categorias na logística, números nas árvores | O risco não sobe nem desce com o mês, e dezembro é vizinho de janeiro |
| **`CAR_INT`** | Vira "eletiva" ou "não eletiva" | Elimina a mudança de registro da seção 3 |
| **Poucas categorias:** sexo, raça/cor, leito | One-hot (uma coluna 0/1 por categoria) na logística, na árvore e na floresta | Não há ordem entre elas |
| **Muitas categorias:** hospital e procedimento | Depende do modelo (abaixo) | O one-hot puro daria 1.182 colunas |
| **Binárias:** fora do município, fim de semana | Sem tratamento | Já são 0 e 1 |

**Muitas categorias.** São 1.097 procedimentos, e 852 têm menos de 50 AIHs. Comparamos duas saídas: juntar as raras em um grupo só ou trocar cada categoria pela sua taxa de óbito (`TargetEncoder`, calculada com validação cruzada interna). A regra, fixada antes, era ficar com o agrupamento, a não ser que o `TargetEncoder` ganhasse mais de 0,005 de PR-AUC.

| Modelo | Raras agrupadas | `TargetEncoder` | Escolha |
| --- | ---: | ---: | --- |
| Regressão logística | 0,2771 | 0,2678 | Raras agrupadas |
| Boosting | 0,2835 | 0,2863 | Raras agrupadas |
| Árvore | 0,2235 | 0,2464 | `TargetEncoder` |
| Floresta | 0,2489 | 0,2833 | `TargetEncoder` |

(Neste teste, a árvore e a floresta usaram folhas de pelo menos 50 AIHs.) Com one-hot, cada corte da árvore separa um só procedimento; com a taxa em uma coluna, um corte separa vários de uma vez. O boosting recebe as categorias como códigos inteiros e as agrupa sozinho.

**Desbalanceamento: peso nas classes não ajudou.** Com `class_weight="balanced"`, o PR-AUC caiu de 0,277 para 0,271 na logística e não mudou no boosting. A probabilidade piorou muito: o Brier foi de 0,044 para 0,156 e de 0,043 para 0,146. Dar a taxa média a todos resulta em 0,051. Ficamos sem peso e tratamos o desbalanceamento na escolha do limiar (seção 7).

## 5. O que o modelo pode saber

*Notebooks [01](notebooks/01_exploracao.ipynb) (seções 9 e 11) e [02](notebooks/02_preparacao.ipynb) (seções 1 e 8).*

**Vazamento** é quando o modelo usa uma informação que não existiria no momento da previsão. Ele parece ótimo na avaliação e não funciona na prática.

### O caso fácil: informação do fim da internação

`COBRANCA` é o motivo de saída. Nenhum dos seus 20 códigos mistura óbito e sobrevivência: quatro deles contêm todos os 6.354 óbitos e mais nada. É o alvo escrito de outra forma.

![Taxa de óbito por motivo de saída](figuras/vazamento_cobranca.png)

Pelo mesmo motivo saem as datas de saída, os dias de permanência, os valores, o procedimento realizado e o uso de UTI. A UTI não é o alvo disfarçado (34,77% de óbito com ela, 3,75% sem), mas acontece depois da entrada.

### O caso difícil: procedimento e diagnóstico

Esta foi a decisão mais difícil. O procedimento solicitado (`PROC_SOLIC`) e o diagnóstico principal (`DIAG_PRINC`) parecem informações da entrada, e são as variáveis que sozinhas mais separam os óbitos. O problema é saber **quando** foram preenchidas. O [manual do SIH](https://www.saude.sp.gov.br/resources/ses/perfil/gestor/homepage/auditoria/manuais/manual_sih_janeiro_2017.pdf) (janeiro de 2017, a versão que conseguimos consultar) diz:

- **Diagnóstico principal** (seção 4.6): é definido após estudo, reflete achados da permanência e pode ser diferente do diagnóstico de admissão. Não é, portanto, uma informação da entrada.
- **Procedimento solicitado** (seção 8): é o pedido na entrada. Se o procedimento muda, o novo código vai para o campo do realizado, e o solicitado permanece.

Pela definição, o procedimento entra e o diagnóstico não. Mas os dados levantam dúvida sobre o procedimento:

- Em 2023, só 42 AIHs tinham procedimento solicitado diferente do realizado; em 2024, 1.109. É pouco provável que a hipótese inicial quase nunca mudasse. A explicação mais provável é que o campo seja preenchido ou ajustado no faturamento. Os dados não provam isso.
- Alguns códigos descrevem coisas que acontecem depois da entrada. Na traqueostomia, 55,6% das AIHs são continuação de outra.
- O tipo de leito (`ESPEC`) acompanha o procedimento e tende a seguir o realizado quando há troca.

![AIHs em que o procedimento realizado difere do solicitado](figuras/proc_solicitado_x_realizado.png)

`COMPLEX` (complexidade), que o plano incluía, saiu: ela vem do procedimento realizado e, sozinha, não separa nada (ROC-AUC de 0,503).

### A decisão

Em vez de esconder a dúvida, medimos quanto ela vale, com conjuntos de variáveis em degraus:

| Conjunto | Variáveis | Logística | Boosting |
| --- | --- | ---: | ---: |
| *Piso* | *Nenhuma* | *0,053* | *0,053* |
| **A0** (seguro na entrada) | Idade, sexo, raça/cor, eletiva, hospital, fora do município, mês, dia da semana, fim de semana | 0,183 | 0,185 |
| **A** (principal) | A0 + procedimento solicitado e leito | **0,277** | **0,283** |
| **B** (sensibilidade) | A + diagnóstico (3 caracteres e capítulo) | 0,301 | 0,306 |
| **A + `COBRANCA`** (vazamento proposital) | A + motivo de saída | 1,000 | 1,000 |

*PR-AUC médio dos 5 folds, com os modelos em configuração padrão.*

![PR-AUC por conjunto de variáveis](figuras/pr_auc_por_conjunto.png)

**Ficamos com o A.** O critério foi a definição do manual, não o desempenho, e o conjunto principal foi fixado antes de treinar os modelos. Na exploração já tínhamos visto que procedimento e diagnóstico, cada um sozinho, eram fortes (PR-AUC de 0,205 e 0,220). O B é um pouco melhor e mesmo assim ficou de fora.

O que a tabela ensina:

- **O A0 já é útil:** mais de 3 vezes o piso, só com o que é seguro na entrada.
- **O maior salto, de 0,09 a 0,10, vem da parte duvidosa.** Se parte dos códigos veio do faturamento, o desempenho em uma admissão real ficaria abaixo do de A. Por isso o resultado de A deve ser lido junto com o de A0.
- **O diagnóstico acrescenta só 0,02**, porque o procedimento já conta boa parte da história: conhecê-lo elimina 76% da incerteza sobre a CID.
- **Uma coluna errada leva a 1,00.** O vazamento grosseiro se denuncia, porque é bom demais. O perigoso é o sutil, em que o ganho é plausível.

## 6. Modelos e busca de hiperparâmetros

*Notebooks [03](notebooks/03_modelos.ipynb) e [04](notebooks/04_busca.ipynb).*

### Os modelos

- **Regressão logística (linear):** cada característica tem um peso que soma ou subtrai do risco. É fácil de explicar, mas supõe que os efeitos apenas se somam.
- **Árvore de decisão:** faz perguntas de sim ou não em sequência. O risco é a taxa de óbito do grupo em que o paciente termina. Sem limite de tamanho, decora o treino.
- **Floresta aleatória (conjunto):** média de muitas árvores independentes, cada uma com pacientes e variáveis sorteados. Os erros de uma compensam parte dos erros das outras.
- **Gradient boosting (escolha livre):** árvores pequenas em sequência, em que cada uma corrige parte do erro das anteriores.

Todos usam o conjunto A e os mesmos 5 folds estratificados: o treino é dividido em 5 partes com a mesma taxa de óbito, e cada parte é prevista por um modelo treinado nas outras 4.

### Em configuração padrão, as árvores decoram

![PR-AUC no treino e na validação](figuras/modelos_padrao.png)

Árvore e floresta fazem 1,000 no treino e caem para 0,083 e 0,233 na validação. O caminho mais curto para medir isso, o `return_train_score` do scikit-learn, não serviu: ele recalcula o `TargetEncoder` de outro jeito ao prever, e a árvore parecia decorar muito menos do que decora. Medimos na mesma tabela que o modelo recebeu para treinar.

### A busca

| Modelo | O que variou | Busca | Melhor combinação |
| --- | --- | --- | --- |
| Regressão logística | `C` | Grade, 11 | `C` = 1 (o padrão) |
| Árvore | Profundidade e folha mínima | Grade, 16 | Profundidade 8, folha de 100 |
| Floresta (300 árvores) | Profundidade, folha mínima e variáveis por corte | Aleatória, 20, mais 3 | Profundidade 8, folha de 20, 75% das variáveis |
| Boosting | Taxa de aprendizado, folhas por árvore, folha mínima e regularização L2 | Aleatória, 30, mais 3 | Taxa de 0,076, 15 folhas, folha de 100, L2 de 100 |

As 3 combinações extras existem porque a floresta e o boosting pararam na borda do intervalo, e a regra permitia estendê-lo uma vez. Mudou quase nada: a floresta foi de 0,2901 para 0,2904, e o boosting ficou igual.

**Houve um ensaio.** Antes da execução final, a mesma busca (mesmos espaços, folds e sementes) rodou inteira uma vez em um script, para testar o código e o tempo. Os melhores valores foram os mesmos. A extensão foi definida depois de ver esse ensaio; as regras de escolha não mudaram por causa dele.

### Por que a floresta, se o boosting teve o maior número

A regra, fixada antes da busca, era: vence o maior PR-AUC, mas, se um modelo mais simples ficar a até 0,005 dele, fica o mais simples. A ordem de simplicidade era logística, árvore, floresta, boosting.

O boosting fez 0,2905 e a floresta, 0,2904. A diferença de 0,0001 é muito menor que o desvio entre os folds (0,009): é um **empate técnico**, e quem decidiu foi a regra. A logística (a 0,0135) e a árvore (a 0,0237) ficaram fora do limite.

A escolha tem um custo: a validação cruzada da floresta leva 175 segundos, contra 10 do boosting. A regra não considerava tempo, e mudá-la depois seria escolher olhando o resultado.

Modelo, hiperparâmetros e limiar foram congelados em **06/12/2026**, em [`src/modelo_congelado.json`](src/modelo_congelado.json) (commit `1b28ab3`), antes de abrir o teste.

## 7. Resultados na validação cruzada

*Notebook [04](notebooks/04_busca.ipynb).*

| Modelo | PR-AUC antes | PR-AUC depois da busca | ROC-AUC | Brier |
| --- | ---: | ---: | ---: | ---: |
| Piso | 0,0534 | – | 0,5000 | 0,0506 |
| Regressão logística | 0,2771 | 0,2771 ± 0,0110 | 0,8748 | 0,0435 |
| Árvore | 0,0833 | 0,2668 ± 0,0096 | 0,8666 | 0,0437 |
| **Floresta (final)** | 0,2330 | **0,2904 ± 0,0088** | 0,8773 | 0,0431 |
| Boosting | 0,2835 | 0,2905 ± 0,0093 | 0,8784 | 0,0431 |

*Média dos 5 folds; ± é o desvio entre eles. Nos modelos, ROC-AUC e Brier são os de depois da busca.*

![PR-AUC antes e depois da busca](figuras/modelos_antes_depois.png)

- **Quem decorava foi quem mais ganhou.** Limitar o tamanho triplicou o PR-AUC da árvore.
- **Os quatro terminam próximos.** Trocar de modelo muda pouco; trocar as variáveis (seção 5) muda muito.
- **Os valores "depois" são levemente otimistas.** Cada um é o melhor de várias tentativas nos mesmos folds, e parte disso é sorte. Só o teste dá um número sem esse viés.

### Limiar de alerta

O limiar é o risco a partir do qual o paciente é sinalizado. Ele foi escolhido nas previsões fora do fold (cada paciente avaliado por um modelo que não o viu), com a meta de recall de pelo menos 80%. O resultado foi **0,0742**, ou 7,4% de risco:

- **Recall de 80,0%:** 5.084 dos 6.354 óbitos são sinalizados; 1.270 escapam.
- **Precisão de 17,9%:** cerca de 1 em cada 6 sinalizados morreu, 3,4 vezes a taxa geral.
- **23,9% dos pacientes são sinalizados.** A precisão baixa é o preço do recall alto ([curva na validação](figuras/curva_precisao_recall.png)).

**A probabilidade pode ser lida como risco.** Dividindo os pacientes em 10 grupos de risco, o previsto e o observado diferem no máximo 0,45 ponto percentual. No grupo mais alto, o modelo prevê 26,1% e morrem 26,4%.

### Duas checagens

**A mesma pessoa no treino e na validação.** Pela chave aproximada, 33,2% das AIHs de validação são de pessoas que também estão no treino do fold. Refizemos a conta com cada pessoa em um fold só, e o PR-AUC não caiu (0,0000 na logística e 0,0008 no boosting). Mantivemos os folds originais.

**Hospitais que o modelo não viu.** Depois da escolha, sem mudar nada dela, deixamos cada hospital inteiro em um fold só. O PR-AUC médio da floresta cai de 0,288 para 0,226, e os outros três modelos caem de forma parecida. O limiar também deixa de valer igual: no maior hospital, o recall vai de 81,4% para 70,3%; em um grupo de 15 hospitais com pouco óbito, os sinalizados vão de 9,6% para 28,3%. O modelo vale para os hospitais que estão no treino. Mesmo entre eles, o recall varia de 67,4% a 84,0% conforme o grupo: os 80% são uma média.

### O que mudou em relação ao plano

| Plano | O que fizemos | Onde está o motivo |
| --- | --- | --- |
| Tirar obstetrícia só pelo leito | Leito e procedimento | Seção 2 |
| Nada sobre doação de órgãos | AIHs de doação fora | Seção 2 |
| `CAR_INT` com todos os códigos | Eletiva ou não eletiva | Seções 3 e 4 |
| Mês e dia da semana como números | Categorias na logística | Seção 4 |
| `class_weight` na busca | Sem peso | Seção 4 |
| Usar `COMPLEX` | Fora | Seção 5 |
| Comparar A e B | A0, A e B | Seção 5 |
| Busca obrigatória em dois modelos | Busca nos quatro | O tempo permitiu |
| Congelar em 29/11 | Congelado em 06/12 | Os notebooks só foram executados em 06/12; a ordem (congelar, depois abrir o teste) foi mantida |

## 8. Resultado no teste e análise de erros

*Notebook [05](notebooks/05_avaliacao_final.ipynb), executado uma única vez, depois do congelamento.*

Cada modelo foi treinado em todo o treino e previu as 64.216 AIHs de 2025. Foram 3.580 óbitos, ou 5,57%, contra 5,34% no treino.

| Modelo | PR-AUC na validação | PR-AUC no teste | ROC-AUC no teste | Brier no teste |
| --- | ---: | ---: | ---: | ---: |
| Piso | 0,0534 | 0,0557 | 0,5000 | 0,0526 |
| Regressão logística | 0,2771 ± 0,0110 | 0,2829 | 0,8716 | 0,0450 |
| Árvore | 0,2668 ± 0,0096 | 0,2732 | 0,8680 | 0,0453 |
| **Floresta (final)** | 0,2904 ± 0,0088 | **0,2943** | 0,8772 | 0,0447 |
| Boosting | 0,2905 ± 0,0093 | 0,3011 | 0,8785 | 0,0444 |

- **O desempenho se manteve.** O PR-AUC sobe junto com a taxa de óbito. Com a taxa do treino, a floresta faria 0,2857, ou 0,005 abaixo da validação, menos que o desvio entre os folds.
- **O boosting foi um pouco melhor que a floresta no teste** (0,3011 contra 0,2943). Em uma conferência à parte, com as previsões salvas, a vantagem dele ficou entre -0,0004 e 0,0129 (intervalo de 95%): ainda compatível com empate, por pouco. A escolha não muda, porque o teste serve para medir o modelo escolhido, não para escolher.

### A floresta no limiar congelado

| | Não sinalizado | Sinalizado |
| --- | ---: | ---: |
| **Sobreviveu** | 46.942 | 13.694 |
| **Morreu** | 609 | 2.971 |

| | Validação | Teste | Intervalo de 95% no teste |
| --- | ---: | ---: | ---: |
| PR-AUC | 0,2904 | 0,2943 | 0,281 a 0,309 |
| ROC-AUC | 0,8773 | 0,8772 | 0,873 a 0,881 |
| Recall | 80,0% | 83,0% | 81,8% a 84,2% |
| Precisão | 17,9% | 17,8% | 17,2% a 18,5% |
| Pacientes sinalizados | 23,9% | 26,0% | 25,6% a 26,3% |
| F1 (média harmônica de precisão e recall) | 0,293 | 0,294 | 0,285 a 0,302 |

*Intervalo por bootstrap: 300 sorteios das previsões do teste, com reposição.*

**O recall subiu porque houve mais alertas, não porque o modelo melhorou.** Os pacientes de 2025 são um pouco mais velhos e há menos internações eletivas, o que provavelmente elevou o risco previsto. Cerca de 5 em cada 6 alertas são de pacientes que sobreviveram.

![Curva de precisão e recall no teste](figuras/teste_precisao_recall.png)

**A probabilidade continua boa, um pouco menos exata.** O risco médio previsto foi de 5,80%, e o óbito observado, de 5,57%. Nos 10 grupos de risco, a maior diferença foi de 1,2 ponto percentual; na validação era de 0,45 ([gráfico de calibração](figuras/teste_calibracao.png)).

### Onde o modelo erra

![Recall por faixa etária no teste](figuras/teste_recall_faixa_etaria.png)

- **Jovens:** só cerca de metade dos óbitos entre 18 e 39 anos é sinalizada, contra 95,1% a partir dos 90. O modelo ordena bem os jovens (ROC-AUC de 0,90), mas o risco de quase todos fica abaixo do limiar. A partir dos 90 anos ele sinaliza 84,5% dos pacientes, e o alerta diz pouco.
- **Lesões e envenenamentos:** recall de 57,2%. É o maior grupo entre os óbitos que escaparam: 134 de 609.
- **Porte do hospital:** recall de 86,4% nos grandes, 75,9% nos médios e 62,6% nos pequenos. É o mesmo efeito: onde o óbito é raro, o risco previsto raramente chega ao limiar.
- **Sexo:** recall de 80,4% nos homens e 86,4% nas mulheres. Os homens que morreram eram mais novos, o que pode explicar a diferença; não testamos.

### Do que o modelo depende

Embaralhamos uma variável por vez e medimos a queda no PR-AUC, em uma amostra de 20 mil AIHs do teste (PR-AUC de 0,278). Três variáveis sustentam o modelo: procedimento solicitado (queda de 0,170), hospital (0,080) e idade (0,057). Isso mostra do que o modelo depende, não o que causa a morte.

![Importância por permutação no teste](figuras/teste_importancia.png)

### As AIHs de doação de 2025

Depois da avaliação, abrimos as 1.329 AIHs que o filtro tirou de 2025. São mesmo registros de doação: todas saíram com o motivo "doador morto", e 1.248 foram abertas no dia do óbito da mesma pessoa, registrado em outra AIH. O aumento vem de dois hospitais, que provavelmente passaram a registrar a avaliação de quase todo possível doador. Sem o filtro, o teste teria 1.329 "sobreviventes" que já estavam mortos.

## 9. Limitações

- **A variável mais importante é a mais duvidosa.** Se o procedimento solicitado foi ajustado no faturamento, o desempenho em uma admissão real seria menor que o medido. O conjunto A0 é o limite conservador (PR-AUC de 0,183 a 0,185), mas só o medimos na validação, com a logística e o boosting em configuração padrão, e não com a floresta final.
- **A linha é uma AIH, não uma internação.** Parte das AIHs continua outra, e nas transferências o desfecho é desconhecido. Alguns "sobreviventes" morreram depois, em outra AIH.
- **Hospitais não vistos.** O teste tem praticamente os mesmos hospitais do treino: os 2 novos somam 13 AIHs. Em hospitais de fora, vale a queda da seção 7.
- **Um limiar só para todos** funciona mal para jovens, trauma e hospitais pequenos.
- **Dados de faturamento, de uma UF só.** Não há sinais vitais, exames nem gravidade, e nada garante o mesmo resultado em outro estado.
- **Os intervalos de 95% podem ser estreitos demais.** O bootstrap trata cada AIH como independente, e a mesma pessoa pode ter várias.
- **A base de origem não é versionada.** Um download futuro pode trazer dados revisados e mudar os números.
- **Não é uma ferramenta clínica.** Nada aqui foi avaliado com profissionais de saúde nem em uso real.

## 10. Conclusão

**Dá para estimar o risco de óbito na admissão?** Em parte. O modelo ordena bem os pacientes (ROC-AUC de 0,877), e o resultado se manteve em um ano que ele não viu. Como alerta, encontra 83,0% dos óbitos, mas sinaliza um quarto dos pacientes, e a maioria dos alertas é falsa. E parte desse desempenho depende de um campo que talvez não esteja pronto na hora da entrada.

O que mais pesou não foi o modelo: depois da busca, os quatro ficaram próximos. Foi decidir o que o modelo podia saber.

**O que faríamos diferente:**

- perguntar a um hospital quando o procedimento solicitado é preenchido, antes de modelar;
- medir o modelo final também com o conjunto A0;
- tentar juntar as AIHs da mesma internação;
- definir, ainda na validação, limiares por faixa etária;
- procurar uma base com dados clínicos da chegada do paciente.

## Fontes

- **Dados:** Sidney da Silva Bissoli, *healthbr-data: Redistribution of Brazilian Public Health Data*, 2026, [card do SIH-RD no Hugging Face](https://huggingface.co/datasets/SidneyBissoli/sih-rd), licença CC-BY 4.0. Baixados em 06/12/2026.
- **Origem dos dados:** Ministério da Saúde, [DATASUS](https://datasus.saude.gov.br/transferencia-de-arquivos/), Sistema de Informações Hospitalares do SUS (SIH/SUS).
- **Regras de preenchimento:** Ministério da Saúde, [Manual Técnico Operacional do SIH](https://www.saude.sp.gov.br/resources/ses/perfil/gestor/homepage/auditoria/manuais/manual_sih_janeiro_2017.pdf), janeiro de 2017. Alguma regra pode ter mudado desde então.
- **Códigos das categorias:** pacote [microdatasus](https://github.com/rfsaldanha/microdatasus/blob/master/R/process_sih.R).
