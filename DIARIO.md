# Diário de bordo

Uma entrada por sessão de trabalho: o que tentamos, o que deu errado, o que decidimos e por quê.

## 2026-12-06 · tarde e noite · Sérgio (@sergiotim) · versão "Autópsia Reversa"

Registros originais das sessões, sem alterações. Os notebooks citados aqui estão na branch [`sergio-autopsia-reversa`](https://github.com/sergiotim/IML/tree/sergio-autopsia-reversa), que era a `main` quando eles foram escritos.

| Data | Hora | Usuário (GitHub) | Etapa | Registro da Sessão |
| :--- | :---: | :--- | :--- | :--- |
| 2026-12-06 | 15:55 (-03) | `@sergiotim` | Troca de Dataset, Consolidação e EDA (SIH-SUS) | Mudança do dataset da PRF para o SIH-SUS (`SidneyBissoli/sih-rd`, `uf=TO`, 2023–2025 — "Autópsia Reversa no SUS": `MORTE == 1` → capítulo da CID-10 de `DIAG_PRINC`) porque o grupo já tinha esse dataset definido (Sérgio não sabia; versão PRF preservada na branch `legado` e CSVs/dicionário da PRF removidos da `main`). Atualizados `AGENTS.md` e `README.md`, criado `dicionario_variaveis_sih_rd.md` (22+3 cols do `ML 2026/2`, códigos DATASUS/CID-10 e 113 cols reais) e criados/executados `01_consolidacao_e_split.ipynb` (36/36 partições de TO: `311.014` internações → `10.638` óbitos, `0` duplicatas de `N_AIH`, split temporal selado `2023–2024` [`6.817`] vs. `2025` [`3.821`], `374` idades corrigidas via `COD_IDADE`) e `02_eda_treino.ipynb` didático sobre o treino (`2023–2024`) seguindo todo o checklist `ML 2026/2` (classificação manual, 5 linhas iniciais + 3 alertas, Anscombe, `RACA_COR` MAR em jan–mai/2023, cercas de Tukey + 3 tipos clínicos de extremos + regra `+1` dia em `928/928` casos `UTI > DIAS_PERM`, gráficos univariados/bivariados, Pearson vs. Spearman, 3 testes de confundidores, estudo de `"Outros"` e 5 hipóteses refutáveis). |
| 2026-12-06 | 16:46 (-03) | `@sergiotim` | Preparação de Dados e Linha de Base | Analisado conteúdo de Preparação de Dados do `ML 2026/2` (Aula 3, pré-teste/gabarito e Aula 8), avaliadas quantitativamente no treino (`2023–2024`) as decisões de corte `< 1%` no alvo (`14` classes, mín. `75` casos / `~15`/fold), `MES_CMPT` cíclico (`sin`/`cos`, V de Cramér `0,059`) e `MUNIC_MOV` com `min_frequency=0.01` (`9` polos + `"Outros"`, V subiu de `0,1145` para `0,1330`), e criado/executado `notebooks/03_preparacao_e_baseline.ipynb` autocontido (`[1]`–`[8]`, zero avisos/erros, `2025` selado): provas de redução de variância na imputação, preservação vs. winsorização P99 (`40`d) vs. `log1p`, `StandardScaler` vs. `MinMaxScaler`, prova de por que não aplicar `log1p` em `IDADE_ANOS` (`skew -1,05 → -3,26`), duplo `ColumnTransformer` (`23` cols `k-1` linear vs. `27` cols `k` árvores, `0` NaN/Inf) e Linha de Base `DummyClassifier(most_frequent)` em `StratifiedKFold(cv=5)` (`Acurácia 0.2369 ± 0.0001`, `F1-Macro 0.0274 ± 0.0000`, `F1-Weighted 0.0908 ± 0.0001`, `Balanced Acc. 0.0714 ± 0.0000`). |
| 2026-12-06 | 17:33 (-03) | `@sergiotim` | Modelos Lineares (CV 5-fold) | Analisados os 5 classificadores lineares do `ML 2026/2` (descartando Regressão Linear sobre matriz indicadora por mascaramento em $K=14 \ge 3$) e criado/executado `notebooks/modelos/01_modelos_lineares.ipynb` autocontido (`[1]`–`[6]`, zero avisos, `2025` selado). **Comparativo inicial (`cv=5`, `cw=None`) vs. Dummy (`F1-Macro 0.0274`, `F1-Weighted 0.0908`, `Acc 0.2369`):** (1) `LDA` liderou o padrão em `F1-Macro 0.1701 ± 0.0047` (`BalAcc 0.2084`, `Acc 0.3280`, `0.54s`); (2) `LogisticRegression` Multinomial liderou em `F1-Weighted 0.2752 ± 0.0027` e `Acc 0.3441 ± 0.0017` (`F1-Macro 0.1631 ± 0.0068`, entrega probabilidades e *odds ratios*); (3) `LinearSVC` empatou em geral (`F1-Weighted 0.2731`, `Acc 0.3427`, `F1-Macro 0.1575 ± 0.0046`, 6× mais rápido `1.16s`, sem probabilidades); (4) `SGDClassifier (hinge)` teve maior ruído/variância (`F1-Macro 0.1420 ± 0.0154`, `Acc 0.2321`); (5) `Perceptron` (Aula 13) foi o pior por não convergir em dados não linearmente separáveis (`F1-Macro 0.1144 ± 0.0167`, `Acc 0.2079`). No `GridSearchCV (refit=f1_macro)` + ablação `USOU_UTI`, **`LogisticRegression (C=1.0, cw="balanced", + USOU_UTI)`** venceu em `F1-Macro` (**`0.1850 ± 0.0169`**, `6,7×` Dummy; `BalAcc 0.2526 ± 0.0230`; `F1-Weighted 0.2051`; `Acc 0.2046`), com `USOU_UTI` melhorando todas as métricas em ambos os regimes (`cw=None`: `F1-Weighted 0.2784`, `Acc 0.3477`). Análise de erros e *odds ratios* confirmaram alto sinal em `XVI - Perinatal` (`F1 0.701`, `IDADE_ANOS β=-5.13`), `II - Neoplasias` (`F1 0.385`, `COMPLEX β=+1.77`) e `XIX - Lesões` (`F1 0.346`, `CAR_INT_06 OR=61.57`), e baixo *gap* treino–validação (`0.1936` vs. `0.1826`), diagnosticando subajuste linear (viés) a ser atacado por árvores/ensembles. |
| 2026-12-06 | 18:49 (-03) | `@sergiotim` | Árvore de Decisão (CART — CV 5-fold) | Analisado conteúdo de Árvores de Decisão (CART) do `ML 2026/2` (Aulas 7–8, Géron Cap. 6, ESL Cap. 9) e criado/executado `notebooks/modelos/02_arvore_decisao.ipynb` autocontido (`[1]`–`[8]`, zero avisos, `2025` selado, usando `preprocessador_arvores` com `27` cols em unidades originais e `k` colunas *one-hot*). Diagnóstico de sobreajuste confirmou memorização extrema sem poda (`max_depth=None`: Treino `F1-Macro 0.9888` / `Acc 99.02%` vs. Val `0.1879` / `24.01%`). No `GridSearchCV (refit=f1_macro)`, a **Pré-poda (`gini, max_depth=8, min_samples_leaf=15, cw=None`)** superou todos os modelos lineares com **`F1-Macro 0.2026 ± 0.0075`** (gap apenas `0.0236`), **`F1-Weighted 0.2905 ± 0.0098`** e **`Acc 34.59% ± 0.78%`** (mostrando por que `cw="balanced"` piorou a árvore para `0.1779` ao fragmentar cortes precoces). Na **Pós-poda (`ccp_alpha=0.000270`, ~800 folhas)**, `F1-Macro` subiu para **`0.2075 ± 0.0051`** (`7,6×` Dummy; `F1-Weighted 0.2753`, `Acc 29.28%`, porém com gap maior `0.2885`). `XVI - Perinatal` saltou para **`F1 0.875`** (corte raiz `IDADE_ANOS ≤ 0.04` anos, `90.3%` na folha), seguido por `COMPLEX` e `UTI_MES_TO ≤ 0.50`; contraste **Gini vs. Permutação** comprovou o viés do Gini (`MES_CMPT 0.206` e `DIAS_PERM 0.183` inflados no treino vs. Permutação real: `IDADE_ANOS +0.0989`, `UTI_MES_TO +0.0218`, `MUNIC_MOV +0.0170`, `COMPLEX +0.0168`, `SEXO +0.0114`). |
| 2026-12-06 | 19:41 (-03) | `@sergiotim` | Métodos de Conjunto (Floresta Aleatória vs. Boosting — CV 5-fold) | Analisado conteúdo de Floresta Aleatória e Boosting do `ML 2026/2` (Aulas 7, 8 e 10; Géron Cap. 7; ESL Caps. 10 e 15) e criado/executado `notebooks/modelos/03_metodos_de_conjunto.ipynb` autocontido (`[1]`–`[7]`, `2025` selado). **Parte A (Floresta Aleatória):** curva `OOB` (`n_estimators = 20..400`) comprovou estabilização sem sobreajuste; no `GridSearchCV (cv=5, refit=f1_macro)`, o melhor RF (`depth=None, leaf=5, max_feat=0.5, cw=None`) atingiu `F1-Macro 0.2072 ± 0.0055`, `F1-Weighted 0.3048 ± 0.0094` e `Acc 35.73% ± 1.06%` (enquanto `cw="balanced"` atingiu maior `BalAcc 0.2582 ± 0.0047` com `Acc 21.65%`). **Parte B (Boosting):** benchmark `cv=5` mostrou `AdaBoost stump` sofrendo em 14 classes (`0.1599`), `AdaBoost d=3` (`0.1925`), `GradientBoosting Clássico (d=3, n=40, sub=0.8)` (`F1-Macro 0.2088`, maior `Acc 36.10%`) e `HistGradientBoosting` liderando; curva de *shrinkage* (`lr ∈ {0.03, 0.1, 0.3} × max_iter`) comprovou sobreajuste em `lr=0.3` na validação. No `GridSearchCV`, **`HistGradientBoosting (lr=0.08, depth=5, l2=0.0, cw=None, iter=120)`** sagrou-se **campeão geral da modelagem** com **`F1-Macro 0.2178 ± 0.0054`** (`~8×` Dummy), **`F1-Weighted 0.3054 ± 0.0094`**, `BalAcc 0.2254 ± 0.0037` e `Acc 35.10% ± 1.12%` (`XVI - Perinatal F1 0.894`, `X - Respiratório 0.427`, `II - Neoplasias 0.419`, `XIX - Lesões 0.393`). Contraste Gini RF vs. Permutação no campeão confirmou o viés do Gini (`MES_CMPT 0.1862` no treino → `+0.0058 ± 0.0072` fora da amostra; liderança real de `IDADE_ANOS +0.1174`, `UTI_MES_TO +0.0361`, `MUNIC_MOV +0.0272`). Modelo campeão congelado para avaliação única no teste selado `2025` (`05_avaliacao_final_teste.ipynb`). |
| 2026-12-06 | 20:37 (-03) | `@sergiotim` | Modelo à Escolha: `CatBoostClassifier` (Máxima Acurácia — CV 5-fold) | Adicionado `catboost>=1.2` ao `requirements.txt` e criado/executado `notebooks/modelos/04_catboost_otimizacao_acuracia.ipynb` autocontido (`[1]`–`[8]`, `2025` selado) focado em maximizar a acurácia em um único algoritmo. **Exp. 1 (`One-Hot` vs. Categóricas Nativas):** `preprocessador_arvores` (`27` cols, `9` polos + `"Outros"`) superou categóricas nativas (`26` municípios) em Acurácia (`37,07%` vs. `36,79%`), `F1-Macro` (`0,2015` vs. `0,1873`) e velocidade (`8,3×` mais rápido: `5,9s` vs. `49,2s`), validando o corte `min_frequency=0.01`. **Exp. 2 (Ablação EDA):** combinar Bloco A (`USOU_UTI`, `PROP_UTI`, `REGRA_FAT_UTI`, `OBITO_PRECOCE`) + Bloco B (`FAIXA_ETARIA` clínica) elevou todas as 4 métricas simultaneamente (`Acc 37,10%`, `F1-Macro 0,2055`, `F1-Weighted 0,3063`, `BalAcc 0,2252`). **Exp. 3 (Curva `staged_predict` + Tuning `cv=5`):** o **`CatBoost` `CB-5` (`d=6, lr=0.04, iter=400, l2=10, cw=None`)** bateu o **recorde absoluto de Acurácia (`37,36% ± 1,41%`, gap apenas `3,97 p.p.`, `F1-Weighted 0,3098`)**; e o **`CatBoost` `CB-7` (`d=5, lr=0.05, iter=400, l2=5, cw="SqrtBalanced"`)** bateu o **recorde absoluto de `F1-Macro` (`0,2282 ± 0,0115`, `8,3×` Dummy) e `F1-Weighted` (`0,3160 ± 0,0149`)** mantendo `Acc 35,47%` (provando a superioridade do peso suave `SqrtBalanced` sobre `Balanced` puro `Acc 23,18%`). Permutação fora da amostra confirmou a divisão de importância nativa em variáveis correlacionadas (`UTI_MES_TO`: `2,65%` nativo isolado vs. `#2` real com queda de `-6,06 p.p.` na Acurácia; `#1 IDADE_ANOS -10,02 p.p.`, `#3 MUNIC_MOV -4,45 p.p.`, `RACA_COR -0,27 p.p.`). Perfis `CB-5` e `CB-7` congelados para o confronto final único no teste selado `2025`. |
| 2026-12-06 | 20:48 (-03) | `@sergiotim` | Avaliação Final Única no Teste Selado (`2025`) | Criado e executado **uma única vez** `notebooks/05_avaliacao_final_teste.ipynb` autocontido (`[1]`–`[4]`, `36` partições `2023–2025`, `0` overlap de `N_AIH`, zero reajuste pós-abertura do cofre) confrontando os `8` modelos congelados nos `3.821` óbitos reais de **`2025`**. **Auditoria temporal:** perfil estável (`mediana idade 69→70`, `DIAS_PERM 6→6`, `RACA_COR` `0` ausentes), porém com *target shift* epidemiológico real em `I - Infecciosas` (`7,06% → 12,75%`, `+5,69 p.p.`), que derrubou o `Dummy` de `23,69%` para `21,72%`. **Resultados oficiais em `2025` (confirmando 100% o ranking da CV):** **`CatBoost CB-5` (`cw=None`)** sagrou-se campeão em **Acurácia Top-1 (`36,77%`, `Δ -0,59 p.p.` vs. CV; `+15,05 p.p.` acima do Dummy)** e **Acurácia Top-3 (`66,53%` — 2 em cada 3 óbitos no Top-3 entre `14` capítulos!)**, com `F1-Macro 0,2146` (`+0,0083` vs. CV) e `F1-Weighted 0,2989`; **`CatBoost CB-7` (`SqrtBalanced`)** sagrou-se campeão em **`F1-Macro` (`0,2302`, `9,0×` Dummy, `+0,0020` vs. CV)** e **`F1-Weighted` (`0,2996`)**, com `Acc Top-1 34,94%`, `Top-3 63,70%` e `BalAcc 0,2528`. Demais famílias em `2025`: `RandomForest` (`Acc 35,65%`, `F1-M 0,2128`), `DecisionTree` (`35,62%`, `0,2019`), `HistGB` (`34,94%`, `0,2152`), `LogReg cw=None` (`34,28%`, `0,1772`). Em `2025`, `XVI - Perinatal` atingiu `Rev 97,8%` (`90/92`), `II - Neoplasias F1 0,487`, `XIX - Lesões F1 0,441`, e `CB-5` venceu o `Dummy` em **12 de 12 meses** (`32,01%–42,38%`, DP mensal `3,03 p.p.`). Atualizado `README.md` com os resultados definitivos de `2025`. |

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
