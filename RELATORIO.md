# Relatório Técnico — Projeto IML (*"Autópsia Reversa no SUS"*)

**Disciplina:** Machine Learning — **ML 2026/2** (Projeto G2)  
**Grupo:** **IML — Instituto Machine Learning**  
**Fonte de Dados:** [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) (DATASUS / SIH-SUS — AIH Reduzida, `uf=TO`, `2023–2025`)  
**Repositório:** [`sergiotim/IML`](https://github.com/sergiotim/IML)

---

## 1. Resumo Executivo

Este relatório consolida o ciclo completo de Ciência de Dados e Machine Learning do projeto **IML — Instituto Machine Learning (*"Autópsia Reversa no SUS"*)**, cujo objetivo é responder à seguinte pergunta preditiva:

> *"Olhando exclusivamente para as internações que terminaram em óbito no Tocantins (`MORTE == 1`), é possível prever o grupo de diagnóstico principal (`DIAG_PRINC`, agrupado por capítulo oficial da CID-10) usando apenas o perfil demográfico do paciente, a época do ano, o município, a complexidade/caráter da internação e o tempo de permanência?"*

A partir das **36 partições mensais** do SIH-SUS para o Tocantins (`2023–2025`, `311.014` internações totais → **`10.638` óbitos únicos**), aplicamos rigorosamente um **split temporal selado** (**Treino = `2023–2024`**, `6.817` óbitos | **Teste selado = `2025`**, `3.821` óbitos, com `0` sobreposição de `N_AIH`), conduzimos EDA didática, preparação de dados encapsulada em `Pipeline`/`ColumnTransformer` (zero *data leakage*), comparação de **5 famílias de modelos** (Lineares, Árvore CART, Floresta Aleatória, Boosting clássico/Histograma e o algoritmo à escolha **`CatBoostClassifier`**) com **busca sistemática de hiperparâmetros em `6` modelos** sob `StratifiedKFold(cv=5)`, e abrimos o conjunto de teste **`2025` uma única vez** com todos os modelos congelados.

### Principais Resultados no Conjunto de Teste Temporal Selado (`2025`, `3.821` Óbitos, `14` Classes)
- **Campeão em Acurácia (`CatBoostClassifier CB-5`, `cw=None`):** atingiu **`36,77%` de Acurácia Top-1** (`+15,05 p.p.` acima do `DummyClassifier` de `21,72%` e **`5,1×`** o acaso uniforme de `7,14%` em `14` classes) e **`66,53%` de Acurácia Top-3** (**`2` em cada `3` óbitos** tiveram a causa real entre os `3` capítulos mais prováveis previstos pelo modelo), com `F1-Macro = 0,2146` e `F1-Weighted = 0,2989`.
- **Campeão em Equilíbrio Multiclasse (`CatBoostClassifier CB-7`, `auto_class_weights="SqrtBalanced"`):** atingiu **`F1-Macro = 0,2302`** (**`9,0×`** o `DummyClassifier` de `0,0255`) e **`F1-Weighted = 0,2996`** (1º lugar geral), mantendo `34,94%` de Acurácia Top-1, `63,70%` de Top-3 e `Balanced Accuracy = 0,2528`.
- **Generalização temporal comprovada:** mesmo diante de um *target shift* real em `2025` (salto de `+5,69 p.p.` em óbitos do Cap. I — Infecciosas e parasitárias), o ranking da validação cruzada (`2023–2024`) previu fielmente os campeões em `2025` (`Δ Acc` de apenas `-0,59 p.p.` no `CB-5`), e o `CB-5` venceu a linha de base em **12 de 12 meses de `2025`** (`32,01%` a `42,38%`, DP mensal `3,03 p.p.`).
- **Conclusão científica honesta:** existe **sinal epidemiológico e estrutural real** (especialmente em óbitos perinatais com `97,8%` de revocação, neoplasias `F1 = 0,487` e lesões/envenenamentos `F1 = 0,441`), mas a convergência das `5` famílias na faixa de `34,3%–36,8%` Top-1 comprova um **teto informacional (erro de Bayes)**: metadados administrativos da AIH permitem **triagem probabilística eficaz (Top-3 de `66,5%`)**, porém não substituem exames, sintomas ou prontuário para cravar entre os `14` capítulos em idosos de clínica médica.

---

## 2. Os Dados, Auditoria Estrutural e Proteção Contra Vazamento

### 2.1. Fonte e Volumes Consolidados (`01_consolidacao_e_split.ipynb`)
Os microdados foram lidos diretamente em modo somente leitura das partições Parquet `healthbr-data/sih/rd/ano=YYYY/mes=MM/uf=TO/` via `pyarrow.fs.S3FileSystem` + `pyarrow.dataset`, utilizando projeção restrita de colunas (sem baixar o dataset nacional completo).

| Ano | Partições (meses) | Internações totais | Óbitos (`MORTE == 1`) | Taxa de óbito (%) | Papel no Split |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 2023 | 12 | 97.521 | 3.194 | 3,28% | Treino |
| 2024 | 12 | 104.677 | 3.623 | 3,46% | Treino |
| 2025 | 12 | 108.816 | 3.821 | 3,51% | **Teste (selado até a Etapa 05)** |
| **Total (2023–2025)** | **36** | **311.014** | **10.638** | **3,42%** | **`64,08%` treino / `35,92%` teste** |

### 2.2. Auditoria Crítica de Qualidade e Regras de Blindagem
1. **Unicidade e zero vazamento temporal:** `10.638` óbitos = `10.638` `N_AIH` únicos (`0` duplicatas, `0` sobreposição entre treino `2023–2024` e teste `2025`, `0` divergências entre `ANO_CMPT` e a partição anual, `0` nulos em `DIAG_PRINC`).
2. **Descoberta crítica — padronização de idade (`COD_IDADE` + `IDADE` → `IDADE_ANOS`):** no esquema do SIH-SUS, `IDADE` bruta não está sempre em anos (`COD_IDADE = 2` indica dias, `3` meses, `4` anos `1–99`, `5` anos `+100`). No treino (`6.817` óbitos), **374 registros (`5,49%`)** precisaram de conversão (`225` recém-nascidos em dias, `90` lactentes em meses e `59` centenários `100–115` anos). Usar `IDADE` bruta teria misturado bebês de `20` dias com jovens adultos de `20` anos, destruindo a separação do Cap. XVI (Perinatal).
3. **Mapeamento oficial CID-10 (3 caracteres):** o alvo `CAPITULO_CID10` foi extraído por letra + 2 dígitos de `DIAG_PRINC`, distinguindo corretamente `D00–D48` (Cap. II — Neoplasias) de `D50–D89` (Cap. III — Sangue), `H00–H59` (Cap. VII) de `H60–H95` (Cap. VIII) e `U00–U99` (Cap. XXII — COVID-19).
4. **Prevenção estrita de *Data Leakage*:**
   - **Excluídas de `X`:** `MORTE` (critério de recorte), `UF_ZI` (constante estadual), `DIAG_PRINC` (origem do alvo), `DIAGSEC1`–`DIAGSEC9` e `CID_MORTE` (vazamento direto de diagnóstico), `PROC_REA` e `PROC_SOLIC` (procedimentos realizados revelam o diagnóstico), e identificadores (`N_AIH`, `CNES`, `CEP`).
   - **Permitidas em `X` (`9` atributos originais):** `IDADE_ANOS`, `SEXO`, `RACA_COR`, `CAR_INT`, `COMPLEX`, `DIAS_PERM`, `UTI_MES_TO`, `MES_CMPT` e `MUNIC_MOV`.
5. **Prevenção estrita de *Data Snooping*:** todos os notebooks de EDA, preparação e modelagem (`02`, `03`, `modelos/01–04`) leram **exclusivamente** as `24` partições de `2023–2024` (garantido por `assert set(ANO_PARTICAO) == {2023, 2024}`).

---

## 3. Análise Exploratória de Dados no Treino (`02_eda_treino.ipynb`)

A EDA foi conduzida exclusivamente sobre os `6.817` óbitos de `2023–2024` seguindo todos os 10 critérios da Aula 2 (`ML 2026/2`):

- **Classificação manual de tipos:** distinguimos variáveis numéricas contínuas/discretas (`IDADE_ANOS`, `DIAS_PERM`, `UTI_MES_TO`) de códigos numéricos nominais (`SEXO`, `RACA_COR`, `CAR_INT`, `MUNIC_MOV`), ordinais (`COMPLEX`: `02` Média vs. `03` Alta Complexidade) e cíclicas (`MES_CMPT`), evitando médias inválidas sobre códigos.
- **Mecanismo de ausentes (`NA ≠ 0`):** após converter os códigos disfarçados de ignorado (`"99"`, `"00"`, `"9"`, `"0"`, `""`), `RACA_COR` apresentou apenas **`6` valores ausentes (`0,088%`)**, **100% concentrados entre jan–mai/2023** — classificado como **MAR** (*aleatório condicional à competência*, posteriormente confirmado por `0` ausentes em `2025`). Os zeros de `DIAS_PERM` (`7,5%` — óbitos em menos de 24h) e `UTI_MES_TO` (`64,3%` — sem internação em UTI) foram confirmados como medições clínicas válidas.
- **Assimetria e classificação clínica de extremos:** `IDADE_ANOS` (`skew = -1,05`, mediana `69,0` anos), `DIAS_PERM` (`skew = +2,28`, mediana `6,0`, máx. `131` dias) e `UTI_MES_TO` (`skew = +3,25`, máx. `100` dias) exigiram Mediana/IQR. Os `377` extremos inferiores de `IDADE_ANOS` (`315` bebês `< 1` ano) representam **outra população misturada** (`61,6%` Cap. XVI — Perinatal) e foram preservados integralmente. A auditoria de consistência revelou ainda `928` casos (`13,61%`) com `UTI_MES_TO > DIAS_PERM`, **100% excedendo em exatamente `+1` dia** devido à regra de faturamento de diárias de UTI do SUS.
- **Relações bivariadas, confundidores e concentração espacial:** `DIAS_PERM × UTI_MES_TO` apresentou forte correlação monotônica (`Spearman = 0,45`), enquanto testes de confundidores confirmaram que idade e rede hospitalar mediam fortemente o risco por capítulo. `MUNIC_MOV` reuniu `26` municípios, com os **`9` polos com `≥ 1%`** concentrando **`95,51%`** dos óbitos (Palmas `40,59%`, Araguaína `26,35%`, Gurupi `11,69%`).
- **Desbalanceamento do alvo:** dos `18` capítulos presentes no treino, o Top 7 somou `86,48%` (liderado por `X - Respiratório` com `23,69%` e `IX - Circulatório` com `19,83%`), enquanto os `5` capítulos com `< 1%` somaram apenas `123` óbitos (`1,80%`), gerando a decisão fundamentada de consolidá-los em `"Outros (< 1% no treino)"` (`14` classes finais, mínimo de `75` casos / `~15` por fold no `cv=5`).

---

## 4. Preparação de Dados e Linha de Base (`03_preparacao_e_baseline.ipynb`)

Seguindo a ordem metodológica da Aula 3 (**Ausentes → Extremos → Escala → Forma → Categóricas**), encapsulada em `Pipeline`/`ColumnTransformer` ajustados dentro de cada fold:

1. **Ausentes:** `SimpleImputer(strategy="median")` para numéricas e `most_frequent` para categóricas (sem indicador de ausência para `RACA_COR` dado `0,088%` de incidência).
2. **Extremos:** preservação integral dos eventos raros clínicos e da população neonatal (provado que remoção ou winsorização agressiva destruiria sinal real).
3. **Forma e Escala (tratamento diferenciado por família):**
   - **`preprocessador_linear` (`23` colunas, `k - 1`):** `log1p` apenas em `DIAS_PERM` e `UTI_MES_TO` (provado que `log1p` em `IDADE_ANOS` piora a assimetria negativa de `-1,05` para `-3,26`!) + `StandardScaler` (preferido ao `MinMaxScaler` na presença de extremos) + `MES_CMPT` cíclico (`MES_SIN`/`MES_COS`) + `COMPLEX` ordinal + `OneHotEncoder(drop="first")` com `min_frequency=0.01` em `MUNIC_MOV` (elevando o V de Cramér de `0,1145` para `0,1330`).
   - **`preprocessador_arvores` (`27` colunas, `k`):** unidades originais sem escalonamento (mantendo regras de decisão legíveis em anos e dias) e `OneHotEncoder(drop=None)` preservando simetria para cortes em árvores.
4. **Linha de Base (`StratifiedKFold`, `cv=5`, `RANDOM_STATE = 42`):**
   - **Dado de 14 faces (acaso uniforme):** `1/14 = 7,14%`.
   - **`DummyClassifier(stratified)`:** Acurácia `14,04% ± 0,50%` | `F1-Macro 0,0707 ± 0,0033`.
   - **`DummyClassifier(most_frequent)` (régua oficial):** Acurácia `23,69% ± 0,01%` | `F1-Macro 0,0274 ± 0,0000` | `F1-Weighted 0,0908 ± 0,0001` | `Balanced Acc. 0,0714 ± 0,0000` (provando por que a acurácia isolada engana em classes desbalanceadas: acerta `23,69%` zerando `13` das `14` classes).

---

## 5. Jornada de Modelagem e Busca de Hiperparâmetros (`cv=5`, Treino `2023–2024`)

Todos os experimentos de seleção de modelos, ablações e buscas de hiperparâmetros foram executados no **mesmo `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`** exclusivamente sobre `2023–2024`.

### 5.1. Resumo das 6 Buscas de Hiperparâmetros Realizadas (Zero Vazamento)
| # | Modelo | Notebook | Hiperparâmetros Otimizados em `cv=5` | Melhor Configuração Encontrada |
| :-: | :--- | :--- | :--- | :--- |
| 1 | `LogisticRegression` | `modelos/01` | `C ∈ {0.01..100}`, `class_weight ∈ {None, "balanced"}` + ablação `USOU_UTI` | `C=1.0`, `+USOU_UTI` (`cw=None` p/ Acc; `cw="balanced"` p/ F1-Macro) |
| 2 | `LinearSVC` | `modelos/01` | `C ∈ {0.01..100}`, `class_weight ∈ {None, "balanced"}` | `C=10.0`, `cw="balanced"` (`F1-Macro 0,1779`) |
| 3 | `DecisionTreeClassifier` | `modelos/02` | Pré-poda (`criterion`, `max_depth`, `min_samples_leaf`, `class_weight`) + Pós-poda (`ccp_alpha`) | Pré-poda: `gini, d=8, leaf=15, cw=None` (`F1-M 0,2026`); Pós-poda: `ccp_alpha=0,00027` (`0,2075`) |
| 4 | `RandomForestClassifier` | `modelos/03` | `max_depth`, `min_samples_leaf`, `max_features`, `class_weight` | `d=None, leaf=5, max_feat=0.5, cw=None` (`Acc 35,73%`, `F1-M 0,2072`) |
| 5 | `HistGradientBoostingClassifier` | `modelos/03` | `learning_rate`, `max_depth`, `l2_regularization`, `class_weight` | `lr=0.08, d=5, l2=0.0, cw=None, iter=120` (`F1-M 0,2178`, `Acc 35,10%`) |
| 6 | **`CatBoostClassifier`** | `modelos/04` | `depth`, `learning_rate`, `iterations`, `l2_leaf_reg`, `auto_class_weights ∈ {None, "SqrtBalanced", "Balanced"}` + representação + ablação FE | **CB-5 (`cw=None`):** `d=6, lr=0.04, iter=400, l2=10` (**`Acc 37,36%`**)<br>**CB-7 (`SqrtBalanced`):** `d=5, lr=0.05, iter=400, l2=5` (**`F1-M 0,2282`**) |

### 5.2. Evolução das Famílias e Descobertas Empíricas em `cv=5`
1. **Modelos Lineares (`modelos/01_modelos_lineares.ipynb`):** entre os `5` classificadores lineares do `ML 2026/2` (`LogisticRegression`, `LinearSVC`, `LDA`, `SGDClassifier` e `Perceptron`), o `Perceptron` (Aula 13) foi o pior (`F1-Macro 0,1144`) por não convergir em classes não linearmente separáveis; `LDA` liderou o benchmark padrão em `F1-Macro` (`0,1701`), mas a **`LogisticRegression` com ablação `USOU_UTI`** venceu após tuning (`cw=None`: `Acc 34,77%`, `F1-W 0,2784`; `cw="balanced"`: `F1-Macro 0,1850`, `BalAcc 0,2526`), com baixo *gap* treino–validação (diagnosticando **viés linear**).
2. **Árvore de Decisão CART (`modelos/02_arvore_decisao.ipynb`):** sem poda (`max_depth=None`), a árvore memorizou o treino (`99,02%` treino vs. `24,01%` validação). Com **pré-poda (`gini, d=8, leaf=15`)**, saltou para **`F1-Macro 0,2026`** (gap de apenas `0,0236`) e revelou regras clínicas legíveis para leigos (corte raiz `IDADE_ANOS ≤ 0,04` isolando `90,3%` de Cap. XVI, seguido de `COMPLEX` e `UTI_MES_TO ≤ 0,50`).
3. **Floresta Aleatória vs. Boosting (`modelos/03_metodos_de_conjunto.ipynb`):** a curva *Out-of-Bag* (`OOB`, `20` a `400` árvores) comprovou que a **Floresta Aleatória** reduz variância sem sobreajuste (`Acc 35,73%`, `F1-W 0,3048`), mas não supera o viés nas classes sobrepostas (`F1-M 0,2072`). No **Boosting**, `AdaBoost stump` sofreu em `14` classes (`F1-M 0,1599`), a curva `learning_rate × max_iter` comprovou sobreajuste em `lr = 0,3`, `GradientBoosting Clássico` atingiu `Acc 36,10%` e **`HistGradientBoosting`** atingiu `F1-Macro 0,2178 ± 0,0054`.
4. **Algoritmo à Escolha — `CatBoostClassifier` (`modelos/04_catboost_otimizacao_acuracia.ipynb`):**
   - **Exp. 1 (`One-Hot` vs. Categóricas Nativas):** o `preprocessador_arvores` (`27` cols, `9` polos + `"Outros"`) superou as categóricas nativas (`26` municípios) em Acurácia (`37,07%` vs. `36,79%`), `F1-Macro` (`0,2015` vs. `0,1873`) e velocidade (`8,3×` mais rápido), pois os `17` micro-municípios com `< 1%` divididos em `14` classes introduziam ruído nas *Ordered Target Statistics*.
   - **Exp. 2 (Ablação de Engenharia de Atributos da EDA):** a combinação **Bloco A (`USOU_UTI`, `PROP_UTI`, `REGRA_FAT_UTI`, `OBITO_PRECOCE`) + Bloco B (`FAIXA_ETARIA` clínica)** (`38` colunas) elevou todas as `4` métricas simultaneamente (`Acc 37,10%`, `F1-M 0,2055`, `F1-W 0,3063`, `BalAcc 0,2252`).
   - **Exp. 3 (Regularização L2 e `SqrtBalanced`):** as árvores simétricas com `l2_leaf_reg=10` (**`CB-5`**) bateram o recorde de **Acurácia (`37,36% ± 1,41%`, gap apenas `3,97 p.p.`)**, enquanto o peso intermediário **`SqrtBalanced`** (**`CB-7`**) bateu os recordes de **`F1-Macro` (`0,2282 ± 0,0115`)** e **`F1-Weighted` (`0,3160 ± 0,0149`)** sem colapsar a acurácia (`35,47%`, contra `23,18%` no `"Balanced"` puro).

---

## 6. Avaliação Final Honesta no Conjunto de Teste Selado (`2025` — `05_avaliacao_final_teste.ipynb`)

Com todos os pré-processamentos e hiperparâmetros **congelados**, abrimos o conjunto de teste **`2025` (`3.821` óbitos) uma única vez**, treinando cada modelo no treino completo (`2023–2024`, `6.817` óbitos) sem nenhum ajuste posterior.

### 6.1. Auditoria Temporal (`2023–2024` vs. `2025`)
O perfil demográfico manteve-se estável (`mediana idade: 69,0 → 70,0` anos; `mediana DIAS_PERM: 6,0 → 6,0` dias; `uso de UTI: 35,7% → 34,6%`; `0` ausentes em `RACA_COR`). Contudo, houve um ***target shift* epidemiológico real em `2025`**: o capítulo **`I - Infecciosas e parasitárias` saltou de `7,06%` para `12,75%` (`+5,69 p.p.`, `487` óbitos)**, reduzindo `X - Respiratório` (`23,69% → 21,72%`) e `IX - Circulatório` (`19,83% → 18,29%`) — o que fez a própria linha de base `DummyClassifier` cair `-1,97 p.p.` (`23,69% → 21,72%`).

### 6.2. Tabela Oficial Consolidada: CV (`2023–2024`) vs. Teste Selado (`2025`)

| Modelo Congelado | Acc CV (`23–24`) | **Acc Top-1 (`2025`)** | `Δ Acc` | **Acc Top-3 (`2025`)** | F1-M CV | **F1-Macro (`2025`)** | **F1-Weighted (`2025`)** | **BalAcc (`2025`)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. `DummyClassifier` (`most_frequent`) | `23,69%` | `21,72%` | `-1,97 p.p.` | `26,51%` | `0,0274` | `0,0255` | `0,0775` | `0,0714` |
| 1. `LogisticRegression` (`cw=None, +USOU_UTI`) | `34,77%` | `34,28%` | `-0,49 p.p.` | `65,30%` | `0,1634` | `0,1772` | `0,2704` | `0,2139` |
| 1. `LogisticRegression` (`cw="balanced", +USOU_UTI`) | `20,46%` | `21,22%` | `+0,76 p.p.` | `47,24%` | `0,1850` | `0,1967` | `0,2096` | **`0,2846`** |
| 2. `DecisionTree` Pré-poda (`gini, d=8, leaf=15`) | `34,59%` | `35,62%` | `+1,03 p.p.` | `63,47%` | `0,2026` | `0,2019` | `0,2900` | `0,2296` |
| 3. `RandomForest` (`d=None, leaf=5, feat=0.5`) | `35,73%` | `35,65%` | `-0,08 p.p.` | `64,72%` | `0,2072` | `0,2128` | `0,2973` | `0,2328` |
| 4. `HistGradientBoosting` (`lr=0.08, d=5, iter=120`) | `35,10%` | `34,94%` | `-0,16 p.p.` | `64,70%` | `0,2178` | `0,2152` | `0,2944` | `0,2299` |
| **5. `CatBoost CB-5` (`cw=None` — Campeão Acc)** | `37,36%` | **`36,77%`** | `-0,59 p.p.` | **`66,53%`** | `0,2063` | `0,2146` | `0,2989` | `0,2370` |
| **5. `CatBoost CB-7` (`SqrtBalanced` — Campeão F1)** | `35,47%` | `34,94%` | `-0,53 p.p.` | `63,70%` | `0,2282` | **`0,2302`** | **`0,2996`** | `0,2528` |

### 6.3. Desempenho por Capítulo da CID-10 e Estabilidade Mensal em `2025`
- **Acertos consistentes onde há assinatura demográfica/hospitalar:**
  - `XVI - Perinatal` (`n = 92`): **`97,8%` de revocação** (`90/92` acertos no `CB-5`, `F1 = 0,865`; `CB-7` `F1 = 0,863`).
  - `II - Neoplasias` (`n = 542`): **`F1 = 0,487`** no `CB-5` (`Rev 58,5%`, `Prec 41,7%`; `CB-7` `Rev 63,1%`, `F1 = 0,476`).
  - `XIX - Lesões e envenenamentos` (`n = 329`): **`F1 = 0,437`** no `CB-5` (`Prec 53,3%`) e **`0,441`** no `CB-7` (`Rev 43,5%`).
  - `X - Aparelho respiratório` (`n = 830`): **`F1 = 0,436`** no `CB-5` (`Rev 68,3%`).
  - `Outros (< 1% no treino)` (`n = 73`): **`F1 = 0,374`** no `CB-5` (`Prec 58,8%`) e **`0,387`** no `CB-7` (`Rev 41,1%`).
  - `IX - Aparelho circulatório` (`n = 699`): **`F1 = 0,356`** no `CB-5` (`Rev 40,1%`).
- **Efeito prático do `SqrtBalanced` (`CB-7`) em `2025`:** enquanto `CB-5` zerou `6` capítulos minoritários para maximizar Acurácia Top-1, `CB-7` recuperou previsões corretas em `4` deles (`III - Sangue F1 0,093`, `VI - Nervoso 0,056`, `XIV - Geniturinário 0,027`, `IV - Endócrinas 0,024`) e quase dobrou `XI - Digestivo` (`0,033 → 0,065`) e `I - Infecciosas` (`0,016 → 0,030`).
- **Monitoramento mês a mês (`Jan`–`Dez/2025`):** sem nenhum re-treino, `CB-5` superou o `DummyClassifier` nos **12 meses de `2025`**, variando entre **`32,01%`** (`Out/2025`, quando `Dummy` caiu para `17,16%`) e **`42,38%`** (`Mar/2025`), com DP mensal de **`3,03 p.p.`** e Acurácia Top-3 média de **`66,58%`** (`61,71%` a `71,72%`).

---

## 7. Interpretabilidade, Limitações e Resposta Final à Pergunta

### 7.1. O Que Realmente Impulsiona as Previsões (Gini/Nativa vs. Permutação Fora da Amostra)
Ao longo dos notebooks `modelos/02–04`, o contraste entre importância nativa no treino e **Importância por Permutação fora da amostra** comprovou duas lições clássicas do `ML 2026/2`:
1. **Viés de alta cardinalidade / ruído no treino:** `MES_CMPT` recebeu importância alta no Gini/nativa (`18,62%` na Floresta; `12,68%` no CatBoost), mas seu impacto real fora da amostra foi marginal ou próximo de zero (`+0,0058 ± 0,0072` no `HistGB`; `+1,19 p.p.` na Acurácia do `CatBoost`). `RACA_COR` ficou sistematicamente em torno de zero ou negativo (`-0,27 p.p.`).
2. **Divisão de importância entre variáveis correlacionadas:** no `CatBoost` com engenharia de atributos, `UTI_MES_TO` isolada recebeu apenas `2,65%` na importância nativa porque dividiu o sinal com `USOU_UTI`, `PROP_UTI` e `REGRA_FAT_UTI`; ao permutar a variável original `UTI_MES_TO` fora da amostra, seu impacto real saltou para **#2 geral (`-6,06 p.p.` na Acurácia)**.
3. **Ranking real fora da amostra (CatBoost `CB-5`, queda na Acurácia):**
   1. **`IDADE_ANOS`** (`-10,02 p.p.`) — fator amplamente dominante;
   2. **`UTI_MES_TO`** (`-6,06 p.p.`) — marcador de gravidade clínica;
   3. **`MUNIC_MOV`** (`-4,45 p.p.`) — reflete a rede hospitalar regional (polos de oncologia, trauma e alta complexidade);
   4. **`DIAS_PERM`** (`-2,73 p.p.`), **`COMPLEX`** (`-1,95 p.p.`), **`MES_CMPT`** (`-1,19 p.p.`), **`SEXO`** (`-1,09 p.p.`), **`CAR_INT`** (`-0,61 p.p.`) e **`RACA_COR`** (`+0,27 p.p.`, sem ganho).

> **Ressalva obrigatória de causalidade:** importância preditiva **não implica causalidade**. O município (`MUNIC_MOV`) ou a internação em UTI (`UTI_MES_TO`) não "causam" neoplasia ou doença circulatória — refletem o fluxo de encaminhamento da rede do SUS e a gravidade do paciente à admissão.

### 7.2. Por Que `36,77%` Top-1 em `14` Classes Não É "Pior que Jogar uma Moeda"
A comparação com uma moeda (`50%`) aplica-se apenas a problemas **binários (`2` classes)**. Em classificação multiclasse com **`14` capítulos da CID-10**, o acaso uniforme equivale a um **dado de 14 faces (`7,14%`)**. Assim:
- **`36,77%` Top-1** representa **`5,1×`** o acaso uniforme e **`+15,05 p.p.`** sobre o melhor chute majoritário (`21,72%`);
- **`66,53%` Top-3** significa que, em **`2` de cada `3` óbitos de `2025`**, o capítulo real estava entre as `3` hipóteses mais prováveis apontadas pelo modelo;
- **`F1-Macro = 0,2302`** (`CB-7`) equivale a **`9,0×`** o desempenho da linha de base (`0,0255`).

### 7.3. Limitações e Trabalhos Futuros
- **Teto informacional (erro de Bayes):** sem sinais vitais, exames laboratoriais, comorbidades prévias ou texto de prontuário, óbitos de pacientes idosos em clínica médica (Cap. I, IV, IX, X, XI, XIV, XVIII) apresentam perfis administrativos sobrepostos.
- **Trabalhos futuros:** incorporar variáveis clínicas disponíveis na admissão (sem vazamento de diagnóstico), testar calibração de probabilidades (`CalibratedClassifierCV`) para uso como ferramenta de **triagem Top-3**, e expandir a análise para outros estados da Região Norte/Brasil avaliando generalização geográfica.

---

## 8. Reprodutibilidade e Mapa do Repositório

Todos os notebooks são **100% autocontidos** (executam do início ao fim com `RANDOM_STATE = 42` tanto localmente via [requirements.txt](./requirements.txt) quanto no **Google Colab**, lendo diretamente as partições oficiais de `SidneyBissoli/sih-rd`):

- [`notebooks/01_consolidacao_e_split.ipynb`](./notebooks/01_consolidacao_e_split.ipynb) — consolidação, auditoria de `N_AIH`, `IDADE_ANOS` e split selado `2023–2024` vs. `2025`.
- [`notebooks/02_eda_treino.ipynb`](./notebooks/02_eda_treino.ipynb) — EDA didática completa (10 critérios `ML 2026/2`, exclusivamente no treino).
- [`notebooks/03_preparacao_e_baseline.ipynb`](./notebooks/03_preparacao_e_baseline.ipynb) — preparação em `ColumnTransformer` (`23` cols linear / `27` cols árvores) e linha de base `DummyClassifier`.
- [`notebooks/modelos/01_modelos_lineares.ipynb`](./notebooks/modelos/01_modelos_lineares.ipynb) — 5 classificadores lineares, `GridSearchCV`, ablação `USOU_UTI` e *Odds Ratios*.
- [`notebooks/modelos/02_arvore_decisao.ipynb`](./notebooks/modelos/02_arvore_decisao.ipynb) — Árvore CART: sobreajuste, pré-poda (`GridSearchCV`), pós-poda (`ccp_alpha`), regras para leigos e Gini vs. Permutação.
- [`notebooks/modelos/03_metodos_de_conjunto.ipynb`](./notebooks/modelos/03_metodos_de_conjunto.ipynb) — Floresta Aleatória (`OOB`) vs. Boosting (`AdaBoost`, `GB`, `HistGB`, curva de *shrinkage*) e ranking unificado em `cv=5`.
- [`notebooks/modelos/04_catboost_otimizacao_acuracia.ipynb`](./notebooks/modelos/04_catboost_otimizacao_acuracia.ipynb) — Algoritmo à escolha (`CatBoostClassifier`): `One-Hot` vs. Nativo, ablação EDA (`Bloco A + B`), `staged_predict` e `None` vs. `SqrtBalanced` vs. `Balanced`.
- [`notebooks/05_avaliacao_final_teste.ipynb`](./notebooks/05_avaliacao_final_teste.ipynb) — Avaliação final **única** no conjunto de teste selado (`2025`), Matrizes de Confusão e estabilidade mês a mês.
- Documentação auxiliar: [`README.md`](./README.md) | [`DIARIO.md`](./DIARIO.md) | [`AGENTS.md`](./AGENTS.md) | [`dicionario_variaveis_sih_rd.md`](./dicionario_variaveis_sih_rd.md).
