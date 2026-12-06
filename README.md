# IML — Instituto Machine Learning ("Perícia Reversa no IML")

> Projeto de estudo em Ciência de Dados e Machine Learning — Disciplina **ML 2026/2** (Projeto G2).

O nome do grupo (**IML — Instituto Machine Learning**) é um trocadilho com *Instituto Médico Legal*, orientando o recorte temático do projeto para **óbitos e perícia** em acidentes de trânsito nas rodovias federais brasileiras.

---

## 1. O Problema

### Pergunta Preditiva ("Perícia Reversa no IML")
> *"Olhando exclusivamente para as vítimas fatais (`mortos == 1`), é possível prever qual foi a `causa_acidente` mais provável apenas a partir do perfil da vítima, do veículo, do horário e da via?"*

### Definição da Tarefa de Machine Learning
- **Tipo de tarefa:** Classificação Multiclasse supervisionada.
- **Variável alvo (`y`):** `causa_acidente` (com avaliação na EDA de treino sobre estabilidade temporal das categorias e eventual agrupamento de causas raríssimas em `"Outras"`).
- **Recorte populacional:** exclusivamente registros de vítimas fatais (`mortos == 1`).
- **Escopo das variáveis explicativas (`X`):** restrito ao perfil da vítima, características do veículo, contexto temporal (horário/data) e características da via/ambiente.

### Motivação e Originalidade
1. **Alinhamento temático:** atua 100% sobre óbitos, funcionando como uma "autópsia/perícia reversa" orientada a dados.
2. **Originalidade:** estudos abertos encontrados com a base da PRF concentram-se majoritariamente em prever gravidade geral (`classificacao_acidente`) ou probabilidade de óbito. Modelar `causa_acidente` exclusivamente dentro do recorte de vítimas fatais (`mortos == 1`) explora um ângulo pouco investigado.
3. **Riqueza técnica:** permite comparar de forma rigorosa diferentes famílias de modelos estudadas na disciplina — linha de base (`DummyClassifier`), Naive Bayes, Regressão Logística, k-NN, SVM, Árvores de Decisão, Random Forest e Boosting (além de eventual comparativo com MLP/Keras) — utilizando validação cruzada e métricas adequadas a desbalanceamento multiclasse.

### Regras Metodológicas Estruturantes
- **Prevenção de *data snooping*:** o conjunto de teste é separado antes da Análise Exploratória (EDA) profunda e avaliado **uma única vez**, ao final do projeto.
- **Prevenção de *data leakage*:**
  - Remoção obrigatória de todas as colunas de desfecho (`mortos`, `estado_fisico`, `ilesos`, `feridos_leves`, `feridos_graves`, `classificacao_acidente`) e variáveis pós-acidente (como `tipo_acidente`) das entradas `X`.
  - Proteção contra vazamento por grupo (*group leakage*) respeitando o identificador do acidente (`id`), já que um mesmo acidente pode envolver múltiplos óbitos.
  - Todo pré-processamento é ajustado exclusivamente no conjunto de treino (ordem da disciplina: **ausentes → extremos → escala → assimetria → categóricas**).
- **Estratégia de divisão Treino/Teste:** **Divisão Temporal** — Treino: **2023–2024** (`11.790` óbitos / `10.083` acidentes únicos, 66,1%) | Teste selado: **2025** (`6.043` óbitos / `5.210` acidentes únicos, 33,9%), com **0 sobreposição de `id`**.

---

## 2. Os Dados

### Fonte e Dicionário
- **Origem:** Base aberta de acidentes de trânsito da **Polícia Rodoviária Federal (PRF)**, na granularidade **por pessoa** (padrão do sistema **BAT**, vigente desde janeiro de 2017).
- **Dicionário de referência:** [`dicionario_variaveis_pessoa_2017.md`](./dicionario_variaveis_pessoa_2017.md).
- **Link oficial de download:** `<!-- TODO: inserir URL oficial do portal de dados abertos da PRF -->` *(a preencher)*.

### Recorte Temporal e Arquivos Locais
Foram selecionados **3 anos consecutivos (2023, 2024 e 2025)** para evitar incompatibilidade com o sistema anterior a 2017 (BR-Brasil) e garantir volume suficiente por classe após o filtro `mortos == 1`, reduzindo risco de *concept drift* de anos mais antigos.

| Arquivo | Ano | Separador | Colunas | Total de linhas | Registros `mortos == 1` | Acidentes únicos (`id`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dataset/acidentes2023.csv` | 2023 | `;` | 35 | 183.361 | 5.627 | 4.858 |
| `dataset/acidentes2024.csv` | 2024 | `;` | 35 | 196.448 | 6.163 | 5.225 |
| `dataset/acidentes2025.csv` | 2025 | `;` | 35 | 194.629 | 6.043 | 5.210 |
| **Total consolidado** | **2023–2025** | `;` | **35** | **574.438** | **17.833** | **15.293** |

### Particularidades Já Mapeadas no Esquema e na EDA do Treino
- Os três arquivos compartilham exatamente as mesmas **35 colunas**, em *encoding* `latin1`, separadas por ponto e vírgula (`;`), com **vírgula decimal (`,`)** em `km`, `latitude` e `longitude` e data em formato ISO `YYYY-MM-DD`.
- Grafia real nos CSVs difere do dicionário em duas colunas sem acento/cedilha: `classificacao_acidente` e `condicao_metereologica`.
- **Ausentes disfarçados e anomalias identificadas:**
  - `sexo`: registros sem identificação vêm como `'Ignorado'` nos CSVs 2023–2025 (convertidos para `NA`).
  - `idade`: nos óbitos de 2023–2024 não há `-1`, mas **`idade == 0` (671 casos no treino, 23,2% dos pedestres)** atua como código disfarçado de ausência não aleatória (MNAR), além de 8 erros impossíveis (`> 110`).
  - `ano_fabricacao_veiculo == 0`: 2.406 casos no treino (1.800 ausências estruturais de pedestres/cavaleiros + bicicletas/sem registro) e 1 erro impossível (`1900`).
  - `tracado_via`: 202 strings multirrótulo em ordem inconsistente que se reduzem a **12 componentes geométricos únicos**.
- **Identificadores não são numéricos contínuos:** `id`, `pesid` e `id_veiculo` servem apenas para auditoria/agrupamento (não entram como *features*); `br` deve ser tratada como variável categórica.

---

## 3. Estrutura do Repositório

```text
IML/
├── .gitignore                          # Ignora .venv/, caches e checkpoints (mantém CSVs versionados)
├── AGENTS.md                           # Regras do repositório para agentes e colaboradores
├── DIARIO.md                           # Diário de bordo cronológico (1 linha por sessão)
├── README.md                           # Visão geral, dados e instruções de execução
├── RELATORIO.md                        # Relatório técnico/científico consolidado (a redigir)
├── requirements.txt                    # Dependências Python do projeto
├── dicionario_variaveis_pessoa_2017.md # Dicionário oficial das 35 variáveis (PRF/BAT)
├── dataset/                            # Dados brutos originais (versionados e somente leitura)
│   ├── acidentes2023.csv
│   ├── acidentes2024.csv
│   └── acidentes2025.csv
└── notebooks/                          # Notebooks 100% autocontidos (local e Google Colab)
    ├── 01_consolidacao_e_split.ipynb   # Consolidação, auditoria estrutural e split temporal selado
    └── 02_eda_treino.ipynb             # Análise Exploratória didática (exclusiva no treino)
```

---

## 4. Como Rodar

Todos os notebooks em `notebooks/` são **100% autocontidos**: dependem **exclusivamente dos 3 arquivos CSV** (`acidentes2023.csv`, `acidentes2024.csv` e `acidentes2025.csv`), funcionando tanto localmente quanto no **Google Colab**.

### 4.1. Rodando no Google Colab
1. Abra qualquer notebook de `notebooks/` no Google Colab.
2. Faça upload dos 3 arquivos CSV (`acidentes2023.csv`, `acidentes2024.csv`, `acidentes2025.csv`) na pasta raiz do Colab (`/content/`) ou em `/content/dataset/`.
3. Execute todas as células (*Ambiente de execução → Executar tudo*).

### 4.2. Rodando Localmente
- **Python:** testado em **Python 3.14** (compatível com Python 3.11+).
- **Dados:** os arquivos brutos já estão versionados em `dataset/` (somente leitura).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.3. Ordem de Execução dos Notebooks
1. [`notebooks/01_consolidacao_e_split.ipynb`](./notebooks/01_consolidacao_e_split.ipynb) — consolida 2023–2025, filtra `mortos == 1`, audita duplicatas/consistência e valida o protocolo determinístico de split temporal selado (`Treino = 2023–2024` | `Teste = 2025`).
2. [`notebooks/02_eda_treino.ipynb`](./notebooks/02_eda_treino.ipynb) — Análise Exploratória didática **exclusivamente sobre o treino** (alinhada aos 8 passos e checklist do `ML 2026/2`).
3. `notebooks/03_preparacao_e_baseline.ipynb` *(a criar)* — preparação de dados (`Pipeline`/`ColumnTransformer`) e linha de base (`DummyClassifier`).
4. `notebooks/04_modelagem_validacao_cruzada.ipynb` *(a criar)* — comparação de modelos com `StratifiedGroupKFold(cv=5)` por `id` e `GridSearchCV`.
5. `notebooks/05_avaliacao_final_teste.ipynb` *(a criar)* — avaliação final **única** no conjunto de teste selado (`2025`).

---

## 5. Resultados Principais

`<!-- TODO: preencher apenas após a avaliação final única no conjunto de teste, com tabela comparativa (média ± desvio padrão na CV e resultado final no teste) -->`

| Modelo | F1-Macro (CV) | F1-Weighted (CV) | Acurácia (CV) | Resultado Final no Teste |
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
- [Dicionário PRF (`dicionario_variaveis_pessoa_2017.md`)](./dicionario_variaveis_pessoa_2017.md) — especificação das 35 variáveis.

### Referências da Disciplina (`ML 2026/2`)
- Slides e pré-teste/gabarito da disciplina **ML 2026/2** (Aulas 2 a 15).
- Tukey, J. W. (1977). *Exploratory Data Analysis*.
- Bruce, P., Bruce, A., & Gedeck, P. *Practical Statistics for Data Scientists*.
- Géron, A. (2019). *Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow*.
- Hastie, T., Tibshirani, R., & Friedman, J. *The Elements of Statistical Learning*.
- `<!-- TODO: adicionar referência ao enunciado oficial do projeto da G2 quando disponível -->`
