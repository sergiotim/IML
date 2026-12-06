# AGENTS.md — Regras do Repositório (Projeto IML)

Este documento define as **regras obrigatórias de operação, metodologia de Machine Learning, organização de notebooks e documentação** para qualquer agente de IA ou colaborador humano que trabalhar neste repositório.

---

## 1. Contexto Rápido do Projeto

- **Grupo / Projeto:** **IML — Instituto Machine Learning** (*"Perícia Reversa no IML"*), disciplina **ML 2026/2**.
- **Pergunta preditiva:** olhando exclusivamente para vítimas fatais (`mortos == 1`), prever a `causa_acidente` mais provável a partir do perfil da vítima, do veículo, do horário e da via.
- **Tarefa:** Classificação Multiclasse (`y = causa_acidente`).
- **Dados:** Microdados abertos da PRF por pessoa (padrão BAT, 35 colunas) de **2023, 2024 e 2025** em `dataset/` e documentados em `dicionario_variaveis_pessoa_2017.md`.

---

## 2. Regra Obrigatória de Diário (`DIARIO.md`) — 1 Linha por Sessão

> **REGRA INEGOCIÁVEL:** Toda vez que um agente for mexer em qualquer coisa no repositório (código, notebooks, dados, experimentos, análises ou documentação), o `DIARIO.md` deve ser atualizado ao final de cada prompt que realizar alterações, mantendo a granularidade de **1 linha por sessão com o agente**.

### Como manter o `DIARIO.md`
1. **Granularidade (1 linha por sessão):**
   - No primeiro prompt da sessão que tocar no repositório, acrescentar **1 nova linha** ao final da tabela em `DIARIO.md` (`| Data | Hora | Usuário (GitHub) | Etapa | Registro da Sessão |`).
   - Nos prompts seguintes da **mesma sessão** que também alterarem algo, **editar/complementar brevemente essa mesma linha** (atualizando a hora da última alteração) em vez de criar novas linhas ou blocos longos.
   - **Nunca apagar nem alterar linhas de sessões anteriores** (*append-only* entre sessões).
2. **Identificar o usuário do GitHub:**
   - Verificar `git config user.name` (preferencialmente configurado com o `@usuario` do GitHub do integrante que está operando a sessão).
   - Se `git config user.name` não estiver definido, verificar o usuário ativo do GitHub (ex.: `gh auth status` ou `remote.origin.url` se dono único) e lembrar o usuário de configurar `git config user.name`.
3. **Registrar data e hora reais:**
   - Obter via comando `date "+%Y-%m-%d | %H:%M (%Z)"` (nunca estimar ou inventar horário).
   - Manter o texto da linha objetivo, conciso e fiel ao que foi efetivamente executado (sem resultados inventados).

---

## 3. Regras Metodológicas de ML (Alinhadas ao `ML 2026/2`)

### 3.1. Regra de Ouro do Conjunto de Teste (Zero *Data Snooping*)
- Consolidar os 3 CSVs, filtrar `mortos == 1`, corrigir ausentes disfarçados do dicionário e **separar o conjunto de teste ANTES da EDA profunda**.
- **É proibido** gerar gráficos de EDA, calcular estatísticas de pré-processamento, decidir agrupamento de classes raras (`"Outras"`), selecionar variáveis ou ajustar hiperparâmetros olhando para o conjunto de teste.
- O conjunto de teste deve ser avaliado **uma única vez**, apenas ao final do projeto, quando pré-processamento, modelos e hiperparâmetros estiverem congelados.

### 3.2. Prevenção de Vazamento de Dados (*Data Leakage* e *Group Leakage*)
- **Colunas de desfecho proibidas em `X`:** `mortos`, `estado_fisico`, `ilesos`, `feridos_leves`, `feridos_graves`, `classificacao_acidente`.
- **Variáveis pós-acidente proibidas no modelo principal:** `tipo_acidente` (manter a modelagem fiel a vítima, veículo, horário e via; qualquer experimento com `tipo_acidente` só pode ocorrer como análise de sensibilidade explicitamente separada).
- **Prevenção de *group leakage* (`id` do acidente):** um mesmo acidente pode gerar múltiplas linhas de óbito com o mesmo alvo `causa_acidente`. Tanto o split Treino/Teste quanto a Validação Cruzada interna devem impedir que vítimas do mesmo `id` apareçam simultaneamente em treino e validação/teste (usando divisão temporal ou `StratifiedGroupKFold` agrupado por `id`).
- **Encapsulamento obrigatório:** toda etapa de imputação, escalonamento, transformação de assimetria e codificação deve viver dentro de `Pipeline` / `ColumnTransformer` do `scikit-learn`, ajustada **exclusivamente no treino** (e dentro de cada fold da CV).

### 3.3. Regras Específicas do Dataset PRF
- **Grafia real das colunas nos CSVs:** atenção a `classificacao_acidente` e `condicao_metereologica` (sem acento/cedilha e com *typo* `metereologica`).
- **Ausentes disfarçados (converter para `NA` imediatamente):**
  - `idade == -1` → `NA`.
  - `sexo` com valor inválido (`inválido` / equivalente exato observado nos CSVs) → `NA`.
  - Avaliar criação de indicadores binários de ausência ($m_i = 1$ quando $x_i = \text{NA}$).
- **Identificadores não são numéricos contínuos:**
  - `id`, `pesid`, `id_veiculo` **nunca** entram como *features* (usar apenas para auditoria de duplicatas e agrupamento).
  - `br` é variável **categórica nominal**, jamais numérica contínua.

### 3.4. Padrão de EDA (Aula 2)
- **Escopo estrito da EDA:** a EDA entrega conhecimento sobre os dados, diagnóstico de qualidade e **hipóteses refutáveis sobre as variáveis** — **NÃO** conclui qual modelo usar, **NÃO** estima acurácia/desempenho final e **NÃO** afirma causalidade.
- Classificar manualmente todas as variáveis em **contínua, discreta, nominal ou ordinal** (evitando confundir códigos numéricos com numéricas, texto de alta cardinalidade com categoria útil ou discreta com ordinal).
- Rodar sempre as 5 linhas de inspeção inicial (`shape`, `dtypes`, `info()`, `head()`, `describe()`) buscando os 3 alertas de `describe()` (contagens divergentes, médias inválidas e máximos distantes da mediana) e **visualizações obrigatórias** (Quarteto de Anscombe).
- Não calcular média de variáveis ordinais ou nominais; reportar média/desvio padrão em distribuições simétricas sem extremos e **mediana/IQR** em distribuições assimétricas ou com extremos.
- Classificar o mecanismo de ausência (*completamente aleatório*, *aleatório condicional* ou *não aleatório*) e classificar extremos pelo critério da **possibilidade** (*erro de registro*, *evento raro verdadeiro* ou *outra população misturada*).
- Usar mapas de calor apenas para triagem inicial, comparando **Pearson vs. Spearman** e inspecionando pares candidatos em gráficos próprios (incluindo dispersão para numérica × numérica).
- Antes de concluir uma associação forte, aplicar o **teste do confundidor** (estratificar por uma terceira variável suspeita).
- Formular **hipóteses úteis** sobre os dados no formato: *variáveis nomeadas + direção esperada + gráfico/estatística de origem + critério refutável* (sem escolher modelo ou prever acurácia na EDA).

### 3.5. Ordem de Preparação de Dados (Aula 3)
Seguir a ordem de dependências da disciplina, sempre ajustada apenas no treino:
1. **Ausentes** (`NA` ≠ `0`; imputação + eventual indicador de ausência).
2. **Extremos** (critério pela **possibilidade** do valor: corrigir/tratar erros impossíveis; preservar eventos raros reais).
3. **Escala** (`StandardScaler` para modelos sensíveis a escala/distância; evitar Min-Max quando houver extremos).
4. **Forma / Assimetria** (tratar variáveis com `|skew| > 1`, ex.: `log(1 + x)` para valores não-negativos — *nota técnica:* quando usar `log1p` em conjunto com `StandardScaler`, aplicar `log1p` antes da padronização ou usar `PowerTransformer(method='yeo-johnson')`, registrando a justificativa matemática).
5. **Categóricas** (codificação ordinal só com ordem real; *one-hot* para nominais, usando `drop='first'`/`k - 1` em modelos lineares como Regressão Logística).

### 3.6. Padrão de Modelagem e Avaliação (Aulas 5, 6, 7, 8, 10, 13–14)
- **Linha de base obrigatória:** sempre comparar modelos contra `DummyClassifier` (classe mais frequente).
- **Métricas multiclasse obrigatórias:** não depender apenas de acurácia em classes desbalanceadas; reportar **F1-Macro**, **F1-Weighted**, **Precisão/Revocação por classe** e **Matriz de Confusão**.
- **Validação Cruzada (`cv=5`, agrupada por `id`):** reportar sempre **média ± desvio padrão**; em caso de empate na média, preferir o modelo de **menor desvio padrão**.
- **Busca de hiperparâmetros:** usar `GridSearchCV` (ou equivalente) apenas dentro do conjunto de treino.
- **Interpretação:** importância de variável em árvores/florestas **não implica causalidade**.

---

## 4. Regras para Jupyter Notebooks (`.ipynb`) e Código

### 4.1. Organização e Nomenclatura
- Todos os notebooks ficam em `notebooks/` com **numeração sequencial** refletindo o fluxo da disciplina e **responsabilidade única** por arquivo:
  - `01_consolidacao_e_split.ipynb`
  - `02_eda_treino.ipynb`
  - `03_preparacao_e_baseline.ipynb`
  - `04_modelagem_validacao_cruzada.ipynb`
  - `05_avaliacao_final_teste.ipynb`
- Não misturar EDA, tuning de hiperparâmetros e avaliação final no teste no mesmo notebook.

### 4.2. Portabilidade Total (Autocontidos para Google Colab)
- **Cada notebook deve ser 100% autocontido**, executando do início ao fim utilizando **exclusivamente os 3 CSVs brutos (`acidentes2023.csv`, `acidentes2024.csv`, `acidentes2025.csv`)** — sem depender de módulos em `src/`, arquivos intermediários em `data/processed/` ou pastas externas.
- A célula inicial de carga de cada notebook deve localizar automaticamente os CSVs tanto no repositório local (`dataset/` ou `../dataset/`) quanto no Google Colab (`./` ou `/content/`), aplicando sempre a mesma função determinística de consolidação, filtro `mortos == 1`, conversão de ausentes disfarçados do dicionário e split temporal selado (`Treino = 2023–2024`, `Teste = 2025`, com descarte imediato do teste nos notebooks 02–04).

### 4.3. Reprodutibilidade e Execução Limpa
- **Regra do *"Restart & Run All"*:** todo notebook entregue ou commitado deve executar do início ao fim em um kernel limpo, com contagem sequencial (`[1], [2], [3]...`), sem erros e sem depender de variáveis criadas fora de ordem.
- **Semente fixa:** definir `RANDOM_STATE = 42` no topo do notebook e propagar para todos os splits, folds e estimadores estocásticos.
- **Caminhos relativos e autodetecção:** usar sempre `pathlib.Path` buscando os CSVs em caminhos relativos (`../dataset`, `dataset`, `.`, `/content`); **nunca** escrever caminhos absolutos de máquina local (ex.: `/home/usuario/...` ou `C:\Users\...`).

### 4.4. Narrativa e Visualizações
- Todo notebook deve abrir com uma **célula Markdown de cabeçalho** informando: objetivo, entradas consumidas (os 3 CSVs), o que o notebook entrega e regras metodológicas aplicáveis.
- Cada gráfico ou tabela relevante deve ser acompanhado de uma **célula Markdown de interpretação** (o que se observa e que hipótese/decisão isso gera) — nunca deixar gráficos soltos sem leitura.
- Gráficos devem ter título claro, rótulos nos eixos, unidades e legenda legível, ficando embutidos diretamente nas saídas do próprio notebook (sem exigir criação de pastas externas de imagens).
- Evitar outputs gigantes em células (não imprimir DataFrames inteiros sem `.head()`, nem logs extensos de treinamento) para manter os diffs de `.ipynb` legíveis no Git.

---

## 5. Governança de Dados, Arquivos e Git

- **Dados brutos versionados e somente leitura:** os arquivos `dataset/acidentes2023.csv`, `dataset/acidentes2024.csv` e `dataset/acidentes2025.csv` **devem permanecer versionados no repositório** para que os notebooks rodem diretamente após o clone (ou após upload dos 3 CSVs no Google Colab), mas são **estritamente somente leitura** (nunca modificar ou sobrescrever os CSVs originais).
- **Política de outputs de `.ipynb` no Git:** manter **outputs leves commitados** (gráficos e tabelas curtas) para visualização direta no GitHub, evitando apenas outputs gigantes (DataFrames inteiros sem `.head()`, logs extensos de treino).
- **Arquivos temporários/ambiente:** não versionar `.venv/`, `__pycache__/` e `.ipynb_checkpoints/`.
- **Honestidade documental:** nunca preencher métricas, contagens de linhas ou conclusões no `README.md`, `DIARIO.md` ou `RELATORIO.md` sem tê-las medido de fato no código.
- **Papel de cada documento:**
  - `README.md` — porta de entrada do projeto (problema, dados, estrutura e como rodar).
  - `DIARIO.md` — registro cronológico enxuto (1 linha por sessão com o agente).
  - `RELATORIO.md` — relato científico/técnico consolidado para avaliação da disciplina.
  - `AGENTS.md` — regras operacionais e metodológicas do repositório.

---

## 6. Checklist Rápido do Agente Antes de Concluir Qualquer Prompt

1. Respeitei o isolamento do conjunto de teste (zero *data snooping* e zero *data leakage*)?
2. Usei apenas caminhos relativos e `RANDOM_STATE = 42` em códigos/notebooks?
3. Se editei notebooks, as células rodam linearmente sem estado oculto, mantendo outputs leves e legíveis?
4. Atualizei a linha da sessão atual no `DIARIO.md` com **data, hora exata e `@usuario_github`**?
5. Se houve mudança estrutural relevante (novos notebooks, dependências ou decisões fechadas), sincronizei o `README.md`?
