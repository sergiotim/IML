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

### Particularidades Já Auditadas na Etapa 01
- **Tipos originais:** todos os campos no Parquet vêm como `string` (convertidos explicitamente para numérico após limpeza de espaços).
- **Integridade:** `0` divergências entre `ANO_CMPT` e a partição anual; `10.638` óbitos correspondem a `10.638` `N_AIH` únicos (`0` duplicatas e `0` sobreposição treino/teste); `0` nulos em `DIAG_PRINC`.
- **Descoberta crítica — `COD_IDADE` + `IDADE` → `IDADE_ANOS`:** no treino (`6.817` óbitos), **374 registros (`5,49%`)** não estavam expressos em anos simples — são `225` recém-nascidos em dias (`COD_IDADE = 2`), `90` lactentes em meses (`COD_IDADE = 3`) e `59` centenários de `100` a `115` anos (`COD_IDADE = 5`, codificados como `0`–`15` em `IDADE` bruta). Padronizar para `IDADE_ANOS` corrige esse viés silencioso.
- **Ausentes disfarçados (Treino 2023–2024):** `RACA_COR` possui `6` códigos `"99"` (`0,088%`, convertidos para `NA`); `SEXO` apresentou `0` ausentes (`1` = Masculino, `3` = Feminino).
- **Local e alvo (Treino 2023–2024):** `MUNIC_MOV` possui **26 municípios hospitalares distintos** no TO (`UF_ZI` representa o código do gestor da AIH, com 13 códigos distintos dominados por `170000`, e fica fora de `X`); foram observados **18 capítulos da CID-10** com proporções estáveis entre 2023 e 2024 (os 7 principais somam `86,48%`, liderados por **X - Aparelho respiratório** com `23,69%`, **IX - Aparelho circulatório** com `19,83%` e **II - Neoplasias** com `14,08%`; 5 capítulos ficam abaixo de `1%`, somando `2,39%`).

---

## 3. Estrutura do Repositório

```text
IML/
├── .gitignore                        # Ignora .venv/, caches e checkpoints
├── AGENTS.md                         # Regras do repositório para agentes e colaboradores
├── DIARIO.md                         # Diário de bordo cronológico (1 linha por sessão)
├── README.md                         # Visão geral, dados e instruções de execução
├── RELATORIO.md                      # Relatório técnico/científico consolidado (a redigir)
├── requirements.txt                  # Dependências Python do projeto
└── notebooks/                        # Notebooks 100% autocontidos (local e Google Colab)
    ├── 01_consolidacao_e_split.ipynb # Consolidação SIH-SUS (TO), auditoria e split temporal selado
    └── ...                           # Demais etapas (02 a 05) a atualizar/criar para o SIH-SUS
```

> *Nota de transição:* os CSVs e o dicionário da PRF foram removidos da `main` (preservados na branch `legado`); apenas a versão anterior de `notebooks/02_eda_treino.ipynb` aguarda atualização para o SIH-SUS na próxima etapa.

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
2. `notebooks/02_eda_treino.ipynb` *(a adaptar para SIH-SUS)* — Análise Exploratória didática **exclusivamente sobre o treino (`2023–2024`)**, incluindo critério de agrupamento de capítulos raros da CID-10 e municípios em `"Outros"`, teste de confundidores e hipóteses refutáveis.
3. `notebooks/03_preparacao_e_baseline.ipynb` *(a criar)* — preparação de dados (`Pipeline`/`ColumnTransformer` na ordem da Aula 3) e linha de base (`DummyClassifier`).
4. `notebooks/04_modelagem_validacao_cruzada.ipynb` *(a criar)* — comparação de Regressão Logística, Árvore de Decisão, Floresta Aleatória e Gradient Boosting/XGBoost/LightGBM com `cv=5` e `GridSearchCV`.
5. `notebooks/05_avaliacao_final_teste.ipynb` *(a criar)* — avaliação final **única** no conjunto de teste selado (`2025`).

---

## 5. Resultados Principais

`<!-- TODO: preencher apenas após a avaliação final única no conjunto de teste (2025), com tabela comparativa (média ± desvio padrão na CV e resultado final no teste) -->`

| Modelo | F1-Macro (CV) | F1-Weighted (CV) | Acurácia (CV) | Resultado Final no Teste (2025) |
| :--- | :---: | :---: | :---: | :---: |
| *A preencher* | — | — | — | — |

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

### Referências da Disciplina (`ML 2026/2`) e Dados
- Dataset [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) (DATASUS / SIH-SUS — AIH Reduzida, `healthbr-data`).
- Slides e pré-teste/gabarito da disciplina **ML 2026/2** (Aulas 2 a 15).
- Tukey, J. W. (1977). *Exploratory Data Analysis*.
- Bruce, P., Bruce, A., & Gedeck, P. *Practical Statistics for Data Scientists*.
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.
- Hastie, T., Tibshirani, R., & Friedman, J. *The Elements of Statistical Learning*.
- `<!-- TODO: adicionar referência ao enunciado oficial do projeto da G2 quando disponível -->`
