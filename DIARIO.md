# Diário de bordo

Uma entrada por sessão de trabalho: o que tentamos, o que deu errado, o que decidimos e por quê.

## 2026-12-06 · tarde · Sérgio (@sergiotim) · versão da `main`

Registros originais das sessões, sem alterações. Os notebooks citados aqui estão na branch `main`.

| Data | Hora | Usuário (GitHub) | Etapa | Registro da Sessão |
| :--- | :---: | :--- | :--- | :--- |
| 2026-12-06 | 15:55 (-03) | `@sergiotim` | Troca de Dataset, Consolidação e EDA (SIH-SUS) | Mudança do dataset da PRF para o SIH-SUS (`SidneyBissoli/sih-rd`, `uf=TO`, 2023–2025 — "Autópsia Reversa no SUS": `MORTE == 1` → capítulo da CID-10 de `DIAG_PRINC`) porque o grupo já tinha esse dataset definido (Sérgio não sabia; versão PRF preservada na branch `legado` e CSVs/dicionário da PRF removidos da `main`). Atualizados `AGENTS.md` e `README.md`, criado `dicionario_variaveis_sih_rd.md` (22+3 cols do `ML 2026/2`, códigos DATASUS/CID-10 e 113 cols reais) e criados/executados `01_consolidacao_e_split.ipynb` (36/36 partições de TO: `311.014` internações → `10.638` óbitos, `0` duplicatas de `N_AIH`, split temporal selado `2023–2024` [`6.817`] vs. `2025` [`3.821`], `374` idades corrigidas via `COD_IDADE`) e `02_eda_treino.ipynb` didático sobre o treino (`2023–2024`) seguindo todo o checklist `ML 2026/2` (classificação manual, 5 linhas iniciais + 3 alertas, Anscombe, `RACA_COR` MAR em jan–mai/2023, cercas de Tukey + 3 tipos clínicos de extremos + regra `+1` dia em `928/928` casos `UTI > DIAS_PERM`, gráficos univariados/bivariados, Pearson vs. Spearman, 3 testes de confundidores, estudo de `"Outros"` e 5 hipóteses refutáveis). |
| 2026-12-06 | 16:46 (-03) | `@sergiotim` | Preparação de Dados e Linha de Base | Analisado conteúdo de Preparação de Dados do `ML 2026/2` (Aula 3, pré-teste/gabarito e Aula 8), avaliadas quantitativamente no treino (`2023–2024`) as decisões de corte `< 1%` no alvo (`14` classes, mín. `75` casos / `~15`/fold), `MES_CMPT` cíclico (`sin`/`cos`, V de Cramér `0,059`) e `MUNIC_MOV` com `min_frequency=0.01` (`9` polos + `"Outros"`, V subiu de `0,1145` para `0,1330`), e criado/executado `notebooks/03_preparacao_e_baseline.ipynb` autocontido (`[1]`–`[8]`, zero avisos/erros, `2025` selado): provas de redução de variância na imputação, preservação vs. winsorização P99 (`40`d) vs. `log1p`, `StandardScaler` vs. `MinMaxScaler`, prova de por que não aplicar `log1p` em `IDADE_ANOS` (`skew -1,05 → -3,26`), duplo `ColumnTransformer` (`23` cols `k-1` linear vs. `27` cols `k` árvores, `0` NaN/Inf) e Linha de Base `DummyClassifier(most_frequent)` em `StratifiedKFold(cv=5)` (`Acurácia 0.2369 ± 0.0001`, `F1-Macro 0.0274 ± 0.0000`, `F1-Weighted 0.0908 ± 0.0001`, `Balanced Acc. 0.0714 ± 0.0000`). |

## 2026-12-06 · 14h30 às 18h · Hugo (@hugbrl09) · troca para o SIH-RD

Sessão feita com um agente de IA (Claude), que auxiliou na escrita e execução dos notebooks a partir do plano do projeto que fizemos anteriormente.

**Por que trocamos de projeto:** o grupo já tinha definido o SIH-RD como dataset, e o Sérgio não sabia quando começou com os dados da PRF. O registro dele está na entrada das 15:55, acima.

### 1. Dados (notebook 00)

**O que tentamos**
- Testar o acesso ao bucket e comparar as 27 UFs na competência 2024-03 antes de escolher uma.
- Baixar 36 meses do Tocantins e aplicar o recorte do plano: adultos, sem obstetrícia, sem longa permanência.

**O que deu errado**
- A leitura quebrou com `ArrowInvalid: Invalid UTF8 sequence in input`. A coluna de texto livre `AUD_JUST` tem bytes inválidos em 4 dos 24 meses do treino.
- O plano supunha 113 colunas fixas. A partir de março de 2025 aparece mais uma, `FONTE_ORC`.
- Filtrar obstetrícia só pelo leito (`ESPEC` 02) não funcionou: sobraram 10.373 AIHs de procedimento obstétrico, com 13 óbitos. Um único hospital concentrava 7.356 delas.
- Apareceram 166 AIHs de doação de órgãos, abertas em nome de quem já tinha morrido e com `MORTE` = 0.

**O que decidimos e por quê**
- UF: Tocantins. Tem cerca de 5,4 mil internações por mês no recorte, então cabe inteiro na máquina, sem amostragem, e ainda dá milhares de óbitos.
- Gravar o bruto direto pelo pyarrow e descartar as colunas de texto livre.
- Excluir também os procedimentos obstétricos e os de doação. A regra foi definida olhando só as AIHs do treino; de 2025 conhecíamos apenas contagens de linhas.
- Manter a AIH como unidade, mesmo sabendo que 6,0% delas parecem continuação de outra. Não há identificador de paciente para juntar com segurança.
- Resultado: 118.925 linhas e 6.354 óbitos no treino (2023-2024); 64.216 linhas no teste (2025), separado e fechado.

### 2. Exploração (notebook 01)

**O que tentamos**
- Responder às dez perguntas do plano e verificar se as variáveis "da admissão" são mesmo conhecidas na admissão.

- **Perguntas:**
    - [ ] Quantas linhas e colunas por ano, e a taxa de óbito por ano e por mês
    - [ ] Percentual de ausentes por coluna, contando vazio, zero e código de "sem informação"
    - [ ] Colunas constantes ou quase vazias, candidatas a sair
    - [ ] Distribuição de idade e registros com `COD_IDADE` diferente de anos
    - [ ] Taxa de óbito por faixa etária, sexo, caráter da internação e capítulo do CID
    - [ ] Concentração por hospital: quantos `CNES` existem e a taxa de óbito nos maiores
    - [ ] Cardinalidade de `DIAG_PRINC`, `PROC_SOLIC`, `CNES` e `MUNIC_RES`
    - [ ] O que é estranho: datas fora do período, idades impossíveis, `N_AIH` repetido, permanência negativa
    - [ ] Teste de vazamento: cruzar `COBRANCA` com `MORTE` e mostrar por que a coluna não pode entrar
    - [ ] Efeito do recorte: quantas linhas e óbitos sobram depois de cada filtro

**O que deu errado**
- Queríamos usar `CID_MORTE` como exemplo de vazamento, mas a coluna é `0000` em todas as linhas, inclusive nos óbitos. Trocamos por `COBRANCA`.
- `PROC_SOLIC` é igual a `PROC_REA` em 99% das AIHs. O procedimento "solicitado" pode ter sido preenchido ou ajustado só no faturamento.
- `COMPLEX`, que o plano tratava como seguro, é atributo do procedimento realizado.
- O site do SIGTAP recusou a conexão, então descrevemos os procedimentos pelo CID mais comum de cada um.

**O que decidimos e por quê** (a decisão mais difícil do trabalho)
- Três conjuntos de variáveis: A0, só o que é seguro na entrada; A, com procedimento solicitado e leito; B, com diagnóstico.
- O principal é o A, pelo critério do manual do SIH e não pelo desempenho: o procedimento solicitado é, por definição, o pedido na entrada; o diagnóstico principal é definido depois de estudar o caso.
- `COMPLEX` sai. `CAR_INT` vira eletiva ou não, porque um hospital mudou a forma de registrar os códigos 05 e 06 entre 2023 e 2024.

### 3. Preparação (notebook 02)

**O que tentamos e o resultado** (PR-AUC médio em 5 folds; o piso é 0,053)

| Tentativa | Resultado | Decisão |
| --- | --- | --- |
| Incluir `COBRANCA` | 1,0000 na logística e 0,9998 no boosting | É o próprio desfecho; serve só de prova do vazamento |
| Incluir o diagnóstico (B) | boosting de 0,283 para 0,306 | Fica fora; o ganho é pequeno e ele não é da admissão |
| Usar só o que é seguro (A0) | boosting em 0,185 | Fica no relatório como limite conservador |
| `TargetEncoder` na logística | piorou de 0,277 para 0,268 | Agrupar categorias raras |
| One-hot na árvore e na floresta | 0,224 e 0,249, contra 0,246 e 0,283 com `TargetEncoder` | `TargetEncoder` nas duas |
| `class_weight="balanced"` | PR-AUC não melhorou; Brier da logística de 0,044 para 0,156 | Sem peso |
| Separar os folds por pessoa | queda de no máximo 0,0008 | Manter `StratifiedKFold`; a regra era trocar se caísse mais de 0,01 |

### 4. Modelos e busca (notebooks 03 e 04)

**O que deu errado**
- A árvore sem limite decorou o treino: PR-AUC de 1,000 no treino e 0,083 na validação. A floresta padrão também: 1,000 e 0,233.
- O `return_train_score` escondia isso e mostrava 0,24 para a árvore no treino, porque o `TargetEncoder` transforma o treino de outro jeito depois do ajuste. Medimos de novo na matriz que o modelo realmente viu.
- A busca não melhorou a logística: o melhor `C` foi 1, que já é o padrão.
- Estender a grade quase não ajudou: +0,0003 na floresta e nada no boosting.
- Demorou demais, cerca de 2 horas. A busca completa rodou duas vezes, um ensaio e a execução final, e só a da floresta leva uns 27 minutos por rodada nesta máquina. Da próxima vez, ensaiar com uma amostra.

**O que decidimos e por quê**
- Regra fixada antes da busca: vence o maior PR-AUC, mas um modelo mais simples a até 0,005 dele tem preferência.
- Boosting 0,2905 e floresta 0,2904: empate. Pela regra, fica a **floresta**.
- Limiar de 0,0742, que dá 80% de recall nas predições fora do fold.
- **Congelamento às 17h37, no commit `1b28ab3`, antes de abrir o teste.**

### 5. Teste (notebook 05)

**O que tentamos**
- Ensaiar o notebook com dados de 2023 e 2024 e só então rodar em 2025, uma única vez.

**O que deu errado**
- Duas das quatro rodadas do ensaio falharam por erro de sintaxe em um rótulo de gráfico. Corrigimos antes de abrir 2025.
- No teste, o boosting foi um pouco melhor que a floresta: 0,3011 contra 0,2943. Não trocamos, porque escolher pelo teste seria usá-lo duas vezes.
- O modelo deixa escapar metade dos óbitos de 30 a 39 anos (recall de 49,7%) e 43% dos óbitos por lesões e envenenamentos.

**O que concluímos**
- O desempenho se manteve em 2025: PR-AUC de 0,294, contra 0,290 na validação. O recall foi de 83,0%, sinalizando 26,0% das internações.
- `PROC_SOLIC` é a variável mais importante e também a mais duvidosa. É a principal limitação do trabalho.
- As 1.329 AIHs que o filtro de doação tirou em 2025, contra 166 no treino, eram mesmo do processo de doação. O filtro estava certo.
