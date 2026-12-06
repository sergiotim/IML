# IML — Instituto Machine Learning ("Autópsia Reversa no SUS")

> Projeto de estudo em Ciência de Dados e Machine Learning — Disciplina **ML 2026/2** (Projeto G2).

O nome do grupo (**IML — Instituto Machine Learning**) é uma brincadeira com *Instituto Médico Legal*, orientando o recorte temático do projeto para **óbitos e perícia** a partir dos microdados públicos de internações hospitalares do SUS no **Tocantins (`uf=TO`)**.

*(Nota: a versão anterior de estudo utilizando a base da PRF está preservada na branch `legado`.)*

---

## 1. O Problema

### Pergunta Preditiva ("Autópsia Reversa no SUS")
> *"Olhando exclusivamente para as internações que terminaram em óbito no Tocantins (`MORTE == 1`), é possível prever o grupo de diagnóstico principal (`DIAG_PRINC`, agrupado por capítulo da CID-10) usando apenas o perfil demográfico do paciente, a época do ano, o município, a complexidade/caráter da internação e o tempo de permanência?"*

### Definição da Tarefa de Machine Learning
- **Tipo de tarefa:** Classificação Multiclasse supervisionada.
- **Variável alvo (`y`):** `CAPITULO_CID10` — capítulo oficial da **CID-10** extraído de `DIAG_PRINC` (avaliando na EDA do treino o agrupamento de capítulos muito raros em `"Outros"`).
- **Recorte populacional:** exclusivamente internações com desfecho de óbito no Tocantins (`MORTE == 1`, `uf=TO`).
- **Entradas (`X`):**
  - **Perfil do paciente:** `IDADE_ANOS` (derivada de `COD_IDADE` + `IDADE`), `SEXO`, `RACA_COR`.
  - **Internação e gravidade:** `CAR_INT`, `COMPLEX`, `DIAS_PERM`, `UTI_MES_TO`.
  - **Tempo e local:** `MES_CMPT`, `MUNIC_MOV` (avaliando consolidação de municípios menos frequentes em `"Outros"` apenas no treino).

### Regras Metodológicas Estruturantes (`ML 2026/2`)
- **Prevenção de *data snooping*:** o conjunto de teste (**2025**) é separado antes da EDA profunda e será avaliado **uma única vez**, ao final do projeto.
- **Prevenção de *data leakage*:**
  - Remoção obrigatória de `MORTE`, `UF_ZI`, `DIAG_PRINC`, `DIAGSEC1`–`DIAGSEC9`, `CID_MORTE`, `PROC_REA` e `PROC_SOLIC`.
  - Identificadores (`N_AIH`, `CNES`, `CEP`) nunca entram como variáveis numéricas contínuas (`N_AIH` é usado apenas para auditar unicidade e garantir zero sobreposição entre treino e teste).
  - Todo pré-processamento é ajustado exclusivamente no treino dentro de `Pipeline`/`ColumnTransformer`, seguindo a ordem da disciplina: **ausentes → extremos → escala → forma → categóricas**.
- **Estratégia de divisão Treino/Teste:** **Divisão Temporal Selada** — **Treino: 2023–2024** (`6.817` óbitos / `6.817` `N_AIH` únicos, `64,08%`) | **Teste selado: 2025** (`3.821` óbitos / `3.821` `N_AIH` únicos, `35,92%`), com **0 duplicatas** e **0 sobreposição de `N_AIH`**.
- **Modelos e avaliação:** comparação entre **linha de base** (`DummyClassifier` classe mais frequente), **Regressão Logística Multinomial**, **Árvore de Decisão** (controlando `max_depth`), **Floresta Aleatória** e **Gradient Boosting / XGBoost / LightGBM**, com validação cruzada (`cv=5`) reportando **média ± desvio padrão**, **F1-Macro**, **F1-Weighted**, **Precisão/Revocação por classe** e **Matriz de Confusão**.

---

## 2. Os Dados

### Fonte e Acesso Particionado
- **Origem:** [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) — microdados individuais de internações hospitalares do SUS (**AIH Reduzida / SIH-SUS**, projeto `healthbr-data`), convertidos para **Apache Parquet** no esquema moderno de **113 colunas** (diagnósticos em CID-10) e particionados por `ano/mes/uf`.
- **Acesso via PyArrow:** leitura direta e somente leitura apenas das partições `healthbr-data/sih/rd/ano=YYYY/mes=MM/uf=TO/` para **2023, 2024 e 2025** (36 partições mensais completas, nunca apontando para a raiz do dataset).

### Volumes Consolidados (`uf=TO`, 2023–2025)

| Ano | Partições (meses) | Internações totais | Óbitos (`MORTE == 1`) | Taxa de óbito (%) | Papel no Split |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 2023 | 12 | 97.521 | 3.194 | 3,28% | Treino |
| 2024 | 12 | 104.677 | 3.623 | 3,46% | Treino |
| 2025 | 12 | 108.816 | 3.821 | 3,51% | **Teste (selado)** |
| **Total (2023–2025)** | **36** | **311.014** | **10.638** | **3,42%** | `64,08%` treino / `35,92%` teste |

### Particularidades Já Auditadas na Consolidação e na EDA do Treino (`2023–2024`)
- **Tipos originais e integridade:** todos os campos no Parquet vêm como `string` (convertidos explicitamente para numérico); `0` divergências entre `ANO_CMPT` e a partição anual; `10.638` óbitos = `10.638` `N_AIH` únicos (`0` duplicatas e `0` sobreposição treino/teste); `0` nulos em `DIAG_PRINC`.
- **Descoberta crítica — `COD_IDADE` + `IDADE` → `IDADE_ANOS`:** no treino (`6.817` óbitos), **374 registros (`5,49%`)** não estavam em anos simples (`225` recém-nascidos em dias, `90` lactentes em meses e `59` centenários `100–115` anos). Padronizar para `IDADE_ANOS` evita corromper a separação entre Cap. XVI (Perinatal) e idosos.
- **Ausentes (`NA ≠ 0`):** `RACA_COR` possui apenas `6` códigos `"99"` (`0,088%`, convertidos para `NA`), **100% concentrados em jan–mai/2023** (mecanismo **MAR** — aleatório condicional à competência); `SEXO` tem `0` ausentes (`1` = Masculino, `3` = Feminino). Zeros de `DIAS_PERM` (`7,5%`) e `UTI_MES_TO` (`64,3%`) são medições clínicas reais.
- **Extremos e regra de faturamento:** `IDADE_ANOS` (`skew = -1,05`), `DIAS_PERM` (`skew = +2,28`, máx. `131` dias) e `UTI_MES_TO` (`skew = +3,25`, máx. `100` dias) exigem Mediana/IQR; os `377` extremos inferiores de idade (`315` bebês `< 1` ano) representam outra população misturada (61,6% Cap. XVI) e **devem ser mantidos**. Os `928` casos (`13,61%`) com `UTI_MES_TO > DIAS_PERM` excedem em **100% exatamente `+1` dia** devido à regra de faturamento de diárias de UTI vs. diferença de datas.
- **Local e alvo (Treino `2023–2024`):** `MUNIC_MOV` reúne **26 municípios** (os **9 polos com `≥ 1%`** concentram **`95,51%`** dos óbitos, liderados por Palmas `40,59%`, Araguaína `26,35%` e Gurupi `11,69%`); `CAPITULO_CID10` apresenta **18 capítulos** estáveis entre 2023 e 2024 (Top 7 = `86,48%`; os 5 capítulos `< 1%` somam `123` óbitos = `1,80%`).
- **Dicionário de referência no repositório:** [`dicionario_variaveis_sih_rd.md`](./dicionario_variaveis_sih_rd.md) (22+3 colunas documentadas no `ML 2026/2`, códigos oficiais DATASUS/CID-10 e inventário completo das 113 colunas).

---

## 3. Estrutura do Repositório

```text
IML/
├── .gitignore                        # Ignora .venv/, caches e checkpoints
├── AGENTS.md                         # Regras do repositório para agentes e colaboradores
├── DIARIO.md                         # Diário de bordo cronológico (1 linha por sessão)
├── README.md                         # Visão geral, dados e instruções de execução
├── RELATORIO.md                      # Relatório técnico/científico consolidado (a redigir)
├── dicionario_variaveis_sih_rd.md    # Dicionário das colunas SIH-SUS (ML 2026/2 + DATASUS + 113 cols)
├── requirements.txt                  # Dependências Python do projeto
└── notebooks/                          # Notebooks 100% autocontidos (local e Google Colab)
    ├── 01_consolidacao_e_split.ipynb   # Consolidação SIH-SUS (TO), auditoria e split temporal selado
    ├── 02_eda_treino.ipynb             # EDA didática completa exclusivamente sobre o treino (2023–2024)
    ├── 03_preparacao_e_baseline.ipynb  # Preparação (5 etapas + ColumnTransformer) e Linha de Base (CV 5-fold)
    ├── 05_avaliacao_final_teste.ipynb  # Avaliação final única no conjunto de teste selado (2025, 3.821 óbitos)
    └── modelos/                        # Exploração didática por família de modelos (exclusivo no treino)
        ├── 01_modelos_lineares.ipynb   # Benchmark 5 lineares, GridSearchCV, ablação USOU_UTI e Odds Ratios
        ├── 02_arvore_decisao.ipynb     # CART: sobreajuste (max_depth), pré/pós-poda, regras e Gini vs. Permutação
        ├── 03_metodos_de_conjunto.ipynb # Random Forest (OOB) vs. Boosting (AdaBoost/GB/HistGB, shrinkage) e ranking final CV
        └── 04_catboost_otimizacao_acuracia.ipynb # Modelo à escolha: CatBoost (One-Hot vs. Nativo, ablação EDA, SqrtBalanced)
```

---

## 4. Como Rodar

Todos os notebooks do fluxo SIH-SUS em `notebooks/` são **100% autocontidos**: leem diretamente as partições Parquet de `SidneyBissoli/sih-rd` (`uf=TO`, 2023–2025) via `pyarrow`, funcionando tanto localmente quanto no **Google Colab** sem necessidade de upload manual de arquivos.

### 4.1. Rodando no Google Colab
1. Abra o notebook desejado de `notebooks/` no Google Colab (verifique se `pyarrow` está disponível; o Colab já inclui `pyarrow`, `pandas` e `scikit-learn` por padrão).
2. Execute todas as células (*Ambiente de execução → Executar tudo*).

### 4.2. Rodando Localmente
- **Python:** testado em **Python 3.14** (compatível com Python 3.11+).
- **Requisito de rede:** acesso à internet para leitura das partições Parquet em `healthbr-data`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.3. Ordem de Execução dos Notebooks
1. [`notebooks/01_consolidacao_e_split.ipynb`](./notebooks/01_consolidacao_e_split.ipynb) — carrega via PyArrow as 36 partições de `uf=TO` (2023–2025), converte tipos, filtra `MORTE == 1`, deriva `IDADE_ANOS` e `CAPITULO_CID10`, audita unicidade de `N_AIH` e aplica o split temporal selado (`Treino = 2023–2024` | `Teste = 2025`).
2. [`notebooks/02_eda_treino.ipynb`](./notebooks/02_eda_treino.ipynb) — Análise Exploratória didática **exclusivamente sobre o treino (`2023–2024`)**, cobrindo os 10 pontos do checklist `ML 2026/2` (classificação manual, 5 linhas iniciais + 3 alertas, Anscombe, mecanismo de ausentes, classificação clínica de extremos, gráficos por tipo, Pearson vs. Spearman, 3 testes de confundidores, estudo de `"Outros"` e 5 hipóteses refutáveis).
3. [`notebooks/03_preparacao_e_baseline.ipynb`](./notebooks/03_preparacao_e_baseline.ipynb) — preparação de dados justificada passo a passo (Ausentes → Extremos → Forma/Escala → Categóricas) encapsulada em `Pipeline`/`ColumnTransformer` (`preprocessador_linear` com `23` colunas `k - 1` vs. `preprocessador_arvores` com `27` colunas `k`), corte `< 1%` no alvo (`14` classes) e `MUNIC_MOV` (`min_frequency=0.01`), `MES_CMPT` cíclico (`sin`/`cos`), auditoria da matriz pronta e linha de base (`DummyClassifier`, `cv=5`).
4. [`notebooks/modelos/01_modelos_lineares.ipynb`](./notebooks/modelos/01_modelos_lineares.ipynb) — comparativo teórico e empírico dos 5 modelos lineares do `ML 2026/2` (`LogisticRegression`, `LinearSVC`, `LDA`, `SGDClassifier`, `Perceptron`), `GridSearchCV` (`C`, `class_weight`), ablação `USOU_UTI`, Matriz de Confusão e interpretação via *Odds Ratios* (`cv=5`, `2025` selado).
5. [`notebooks/modelos/02_arvore_decisao.ipynb`](./notebooks/modelos/02_arvore_decisao.ipynb) — Árvore de Decisão (CART) com `preprocessador_arvores` (`27` cols em unidades originais), diagnóstico de sobreajuste (`max_depth`), pré-poda (`GridSearchCV`) vs. pós-poda (`ccp_alpha`), Matriz de Confusão, regras legíveis para leigos e contraste Gini vs. Permutação (`cv=5`, `2025` selado).
6. [`notebooks/modelos/03_metodos_de_conjunto.ipynb`](./notebooks/modelos/03_metodos_de_conjunto.ipynb) — comparativo entre **Floresta Aleatória** (curva `OOB` + `GridSearchCV`) e **Boosting** (`AdaBoost`, `GradientBoosting` clássico, curva de *shrinkage* `learning_rate × max_iter` e `HistGradientBoosting` com `GridSearchCV`), ranking consolidado das 4 famílias em `cv=5`, análise de erros, Gini vs. Permutação e congelamento do campeão (`2025` selado).
7. [`notebooks/modelos/04_catboost_otimizacao_acuracia.ipynb`](./notebooks/modelos/04_catboost_otimizacao_acuracia.ipynb) — modelo à escolha (`CatBoostClassifier`) focado em máxima acurácia em um único algoritmo: teste `One-Hot` vs. categóricas nativas (`26` municípios), ablação de engenharia de atributos da EDA (`USOU_UTI`, `PROP_UTI`, `REGRA_FAT_UTI`, `OBITO_PRECOCE`, `FAIXA_ETARIA`), curva `staged_predict`, tuning em `cv=5` (`None` vs. `SqrtBalanced` vs. `Balanced`) e importância nativa vs. permutação (`2025` selado).
8. [`notebooks/05_avaliacao_final_teste.ipynb`](./notebooks/05_avaliacao_final_teste.ipynb) — avaliação final **única** dos modelos congelados no conjunto de teste selado (**`2025`**, `3.821` óbitos), comparando CV (`2023–2024`) vs. Teste (`2025`) em Acurácia Top-1, Acurácia Top-3, `F1-Macro`, `F1-Weighted`, `Balanced Accuracy`, Matrizes de Confusão e estabilidade mensal (`Jan`–`Dez/2025`).

---

## 5. Resultados Principais

> Resultados de validação cruzada (`StratifiedKFold`, `cv=5`) obtidos **exclusivamente sobre o treino (`2023–2024`, `14` classes)** e avaliação final **única** dos modelos congelados no conjunto de teste temporal selado (**`2025`**, `3.821` óbitos — sem qualquer reajuste posterior).

| Modelo | F1-Macro (CV) | F1-Weighted (CV) | Balanced Acc. (CV) | Acurácia (CV) | Teste Selado `2025` (`Acc Top-1 \| Top-3 \| F1-Macro`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `DummyClassifier` (`most_frequent` — régua) | `0.0274 ± 0.0000` | `0.0908 ± 0.0001` | `0.0714 ± 0.0000` | `0.2369 ± 0.0001` | `21,72% \| 26,51% \| 0.0255` |
| `DummyClassifier` (`stratified` — referência) | `0.0707 ± 0.0033` | `0.1389 ± 0.0050` | `0.0705 ± 0.0032` | `0.1404 ± 0.0050` | — |
| `Perceptron` (Aula 13 — referência linear) | `0.1144 ± 0.0167` | `0.1685 ± 0.0121` | `0.1459 ± 0.0296` | `0.2079 ± 0.0126` | — |
| `SGDClassifier` (`loss="hinge"`) | `0.1420 ± 0.0154` | `0.2119 ± 0.0311` | `0.1699 ± 0.0188` | `0.2321 ± 0.0309` | — |
| `LinearDiscriminantAnalysis` (`LDA`) | `0.1701 ± 0.0047` | `0.2701 ± 0.0061` | `0.2084 ± 0.0021` | `0.3280 ± 0.0076` | — |
| `LinearSVC` (`C=10, cw="balanced"`) | `0.1779 ± 0.0096` | `0.2332 ± 0.0113` | `0.2375 ± 0.0131` | `0.2464 ± 0.0128` | — |
| `LogisticRegression` (`C=1.0, cw=None, +USOU_UTI`) | `0.1634 ± 0.0058` | `0.2784 ± 0.0048` | `0.1999 ± 0.0030` | `0.3477 ± 0.0049` | `34,28% \| 65,30% \| 0.1772` |
| `LogisticRegression` (`C=1.0, cw="balanced", +USOU_UTI`) | `0.1850 ± 0.0169` | `0.2051 ± 0.0130` | `0.2526 ± 0.0230` | `0.2046 ± 0.0155` | `21,22% \| 47,24% \| 0.1967` |
| `DecisionTreeClassifier` (Pré-poda: `gini, d=8, leaf=15, cw=None`) | `0.2026 ± 0.0075` | `0.2905 ± 0.0098` | `0.2207 ± 0.0055` | `0.3459 ± 0.0078` | `35,62% \| 63,47% \| 0.2019` |
| `DecisionTreeClassifier` (Pós-poda: `gini, ccp_alpha=0.00027`) | `0.2075 ± 0.0051` | `0.2753` | — | `0.2928` | — |
| `RandomForestClassifier` (`d=None, leaf=5, feat=0.5, cw=None`) | `0.2072 ± 0.0055` | `0.3048 ± 0.0094` | `0.2189 ± 0.0062` | `0.3573 ± 0.0106` | `35,65% \| 64,72% \| 0.2128` |
| `RandomForestClassifier` (`d=14, leaf=5, feat=sqrt, cw="balanced"`) | `0.2064 ± 0.0064` | `0.2191 ± 0.0099` | `0.2582 ± 0.0047` | `0.2165 ± 0.0074` | — |
| `GradientBoostingClassifier` (`d=3, n=40, sub=0.8`) | `0.2088 ± 0.0081` | `0.3040 ± 0.0145` | `0.2242 ± 0.0069` | `0.3610 ± 0.0157` | — |
| `HistGradientBoostingClassifier` (`lr=0.08, d=5, l2=0, cw=None`) | `0.2178 ± 0.0054` | `0.3054 ± 0.0094` | `0.2254 ± 0.0037` | `0.3510 ± 0.0112` | `34,94% \| 64,70% \| 0.2152` |
| **`CatBoostClassifier` (`CB-5: onehot+FE, d=6, lr=0.04, l2=10, cw=None` — Campeão Acc)** | `0.2063 ± 0.0063` | `0.3098 ± 0.0115` | `0.2268 ± 0.0058` | **`0.3736 ± 0.0141`** | **`36,77% \| 66,53%`** `\| 0.2146` |
| **`CatBoostClassifier` (`CB-7: onehot+FE, d=5, lr=0.05, l2=5, cw="SqrtBalanced"` — Campeão F1)** | **`0.2282 ± 0.0115`** | **`0.3160 ± 0.0149`** | `0.2466 ± 0.0103` | `0.3547 ± 0.0170` | `34,94% \| 63,70% \|` **`0.2302`** |
| `CatBoostClassifier` (`CB-9: onehot+FE, d=5, lr=0.05, l2=5, cw="Balanced"`) | `0.2155 ± 0.0150` | `0.2446 ± 0.0155` | **`0.2607 ± 0.0194`** | `0.2318 ± 0.0149` | — |

---

## 6. Equipe e Documentação

### Integrantes — Grupo IML
`<!-- TODO: adicionar nome completo e usuário GitHub dos integrantes -->`
- `@sergiotim` — `<!-- Nome / papel -->`
- `<!-- Adicionar demais integrantes -->`

### Documentos do Projeto
- [Diário de Bordo (`DIARIO.md`)](./DIARIO.md) — registro cronológico de decisões, experimentos e alterações.
- [Relatório Técnico (`RELATORIO.md`)](./RELATORIO.md) — documento consolidado de resultados e análises.
- [Regras do Repositório (`AGENTS.md`)](./AGENTS.md) — convenções metodológicas, de código e de notebooks.
- [Dicionário SIH-SUS (`dicionario_variaveis_sih_rd.md`)](./dicionario_variaveis_sih_rd.md) — documentação das colunas, códigos DATASUS/CID-10 e inventário das 113 variáveis.

### Referências da Disciplina (`ML 2026/2`) e Dados
- Dataset [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) (DATASUS / SIH-SUS — AIH Reduzida, `healthbr-data`).
- Slides e pré-teste/gabarito da disciplina **ML 2026/2** (Aulas 2 a 15).
- Tukey, J. W. (1977). *Exploratory Data Analysis*.
- Bruce, P., Bruce, A., & Gedeck, P. *Practical Statistics for Data Scientists*.
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.
- Hastie, T., Tibshirani, R., & Friedman, J. *The Elements of Statistical Learning*.
- `<!-- TODO: adicionar referência ao enunciado oficial do projeto da G2 quando disponível -->`
