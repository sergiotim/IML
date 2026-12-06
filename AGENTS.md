# AGENTS.md — Regras do Repositório (Projeto IML)

Este documento define as **regras obrigatórias de operação, metodologia de Machine Learning, organização de notebooks e documentação** para qualquer agente de IA ou colaborador humano que trabalhar neste repositório.

---

## 1. Contexto Rápido do Projeto

- **Grupo / Projeto:** **IML — Instituto Machine Learning** (*"Autópsia Reversa no SUS"*), disciplina **ML 2026/2**.
- **Pergunta preditiva:** olhando exclusivamente para as internações que terminaram em óbito no Tocantins (`MORTE == 1`), prever o grupo de diagnóstico principal (`DIAG_PRINC`, agrupado por **capítulo da CID-10**) usando apenas o perfil demográfico do paciente, a época do ano, o município, a complexidade/caráter da internação e o tempo de permanência.
- **Tarefa:** Classificação Multiclasse (`y = CAPITULO_CID10`, extraído de `DIAG_PRINC`).
- **Dados:** [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) — microdados individuais de internações hospitalares do SUS (AIH Reduzida / SIH-SUS, esquema moderno de 113 colunas, diagnósticos em CID-10), hospedados em Parquet particionado por `ano/mes/uf` (`healthbr-data/sih/rd/ano=YYYY/mes=MM/uf=TO/`) nos anos de **2023, 2024 e 2025**. *(O experimento anterior com a base da PRF está preservado na branch `legado`.)*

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
- Carregar as partições de `uf=TO` (2023–2025), converter tipos, filtrar `MORTE == 1`, converter ausentes disfarçados do dicionário e **separar o conjunto de teste temporal ANTES da EDA profunda**:
  - **Treino:** `2023–2024`
  - **Teste selado:** `2025`
- **É proibido** gerar gráficos de EDA, calcular estatísticas de pré-processamento, decidir agrupamento de capítulos raros da CID-10 ou de municípios em `"Outros"`, selecionar variáveis ou ajustar hiperparâmetros olhando para o conjunto de teste (`2025`).
- O conjunto de teste (`2025`) deve ser avaliado **uma única vez**, apenas ao final do projeto (`05_avaliacao_final_teste.ipynb`), quando pré-processamento, modelos e hiperparâmetros estiverem congelados.

### 3.2. Prevenção de Vazamento de Dados (*Data Leakage*)
- **Colunas proibidas em `X` (desfecho, diagnóstico, procedimento ou gestor):** `MORTE`, `UF_ZI`, `DIAG_PRINC`, `DIAGSEC1` a `DIAGSEC9`, `CID_MORTE`, `PROC_REA`, `PROC_SOLIC`.
- **Identificadores proibidos como variáveis numéricas contínuas:** `N_AIH`, `CNES`, `CEP` (usar `N_AIH` apenas para auditoria de duplicatas e verificação de zero sobreposição entre treino e teste).
- **Entradas permitidas em `X`:**
  - Perfil demográfico: `IDADE_ANOS` (derivada de `COD_IDADE` + `IDADE`), `SEXO`, `RACA_COR`.
  - Internação e gravidade: `CAR_INT`, `COMPLEX`, `DIAS_PERM`, `UTI_MES_TO`.
  - Tempo e local: `MES_CMPT`, `MUNIC_MOV` (avaliando agrupamento de municípios pouco frequentes em `"Outros"` ajustado apenas no treino).
- **Encapsulamento obrigatório:** toda etapa de imputação, agrupamento de categorias raras, escalonamento, transformação de assimetria e codificação deve viver dentro de `Pipeline` / `ColumnTransformer` do `scikit-learn`, ajustada **exclusivamente no treino** (e dentro de cada fold da validação cruzada).

### 3.3. Regras Específicas do Dataset SIH-SUS (`SidneyBissoli/sih-rd`)
- **Acesso particionado via PyArrow:** ler **exclusivamente** as partições `healthbr-data/sih/rd/ano=YYYY/mes=MM/uf=TO/` para `2023`, `2024` e `2025` via `pyarrow.fs.S3FileSystem` + `pyarrow.dataset`, usando projeção de colunas — **nunca** apontar para a raiz do dataset.
- **Conversão explícita de tipos:** todos os campos no Parquet vêm como `string`; remover espaços e converter explicitamente para numérico (`ANO_CMPT`, `MES_CMPT`, `MORTE`, `IDADE`, `DIAS_PERM`, `UTI_MES_TO`) antes da EDA.
- **Padronização obrigatória da idade (`COD_IDADE` + `IDADE` → `IDADE_ANOS`):** no SIH-SUS, `COD_IDADE` define a unidade da `IDADE` (`2` = dias, `3` = meses, `4` = anos 1–99, `5` = anos + 100). Nunca usar `IDADE` bruta sem `COD_IDADE`.
- **Ausentes disfarçados (converter para `NA` imediatamente):**
  - `RACA_COR` com código de ignorado/sem informação (`"99"`, `"00"`, `"9"`, `"0"`, `""`) → `NA`.
  - `SEXO` com código inválido/ignorado (`"0"`, `"9"`, `""`) → `NA` (`"1"` = Masculino, `"3"` = Feminino).
  - Avaliar criação de indicadores binários de ausência ($m_i = 1$ quando $x_i = \text{NA}$) quando o mecanismo não for aleatório.
- **Mapeamento oficial da CID-10 (3 caracteres):** extrair o capítulo a partir de `DIAG_PRINC` usando letra + 2 dígitos (nunca só a 1ª letra), distinguindo corretamente `D00–D48` (Cap. II) vs. `D50–D89` (Cap. III), `H00–H59` (Cap. VII) vs. `H60–H95` (Cap. VIII) e `U00–U99` (Cap. XXII).

### 3.4. Padrão de EDA (Aula 2)
- **Escopo estrito da EDA:** a EDA entrega conhecimento sobre os dados, diagnóstico de qualidade e **hipóteses refutáveis sobre as variáveis** — **NÃO** conclui qual modelo usar, **NÃO** estima acurácia/desempenho final e **NÃO** afirma causalidade.
- Classificar manualmente todas as variáveis em **contínua, discreta, nominal ou ordinal** (evitando confundir códigos numéricos como `MUNIC_MOV`, `SEXO`, `RACA_COR`, `CAR_INT` e `COMPLEX` com variáveis numéricas).
- Rodar sempre as 5 linhas de inspeção inicial (`shape`, `dtypes`, `info()`, `head()`, `describe()`) buscando os 3 alertas de `describe()` (contagens divergentes, médias inválidas e máximos distantes da mediana) e **visualizações obrigatórias** (Quarteto de Anscombe).
- Não calcular média de variáveis ordinais ou nominais; reportar média/desvio padrão em distribuições simétricas sem extremos e **mediana/IQR** em distribuições assimétricas ou com extremos.
- Classificar o mecanismo de ausência (*completamente aleatório*, *aleatório condicional* ou *não aleatório*) e classificar extremos pelo critério da **possibilidade biológica/clínica** (*erro de registro*, *evento raro verdadeiro* ou *outra população misturada*).
- Usar mapas de calor apenas para triagem inicial, comparando **Pearson vs. Spearman** e inspecionando pares candidatos em gráficos próprios (incluindo dispersão para numérica × numérica).
- Antes de concluir uma associação forte, aplicar o **teste do confundidor** (estratificar por uma terceira variável suspeita).
- Formular **hipóteses úteis** sobre os dados no formato: *variáveis nomeadas + direção esperada + gráfico/estatística de origem + critério refutável* (sem escolher modelo ou prever acurácia na EDA).

### 3.5. Ordem de Preparação de Dados (Aula 3)
Seguir a ordem de dependências da disciplina, sempre ajustada apenas no treino:
1. **Ausentes** (`NA` ≠ `0`; imputação + eventual indicador de ausência).
2. **Extremos** (critério pela **possibilidade biológica/clínica**: corrigir/tratar erros impossíveis; preservar eventos raros reais).
3. **Escala** (`StandardScaler` ajustado só no treino para modelos sensíveis a escala/estabilidade como Regressão Logística; evitar Min-Max quando houver extremos).
4. **Forma / Assimetria** (avaliar assimetria de `DIAS_PERM` e `UTI_MES_TO` quando `|skew| > 1`; testar `log(1 + x)` para valores não-negativos — *nota técnica:* quando usar `log1p` em conjunto com `StandardScaler`, aplicar `log1p` antes da padronização ou usar `PowerTransformer(method='yeo-johnson')`, registrando a justificativa matemática).
5. **Categóricas** (codificação ordinal só com ordem real; *one-hot* para nominais, usando `drop='first'` / `k - 1` na Regressão Logística e mantendo as `k` colunas sem prejuízo em árvores).

### 3.6. Padrão de Modelagem e Avaliação (Aulas 5, 6, 7, 8, 10, 13–14)
- **Linha de base obrigatória:** sempre comparar modelos contra `DummyClassifier` (classe mais frequente).
- **Famílias obrigatórias de comparação:**
  - **1 modelo linear:** Regressão Logística Multinomial.
  - **1 modelo interpretável:** Árvore de Decisão (controlando `max_depth` para evitar sobreajuste e extrair regras legíveis para leigos).
  - **Métodos de conjunto:** Floresta Aleatória (*Random Forest*) e Gradient Boosting / XGBoost / LightGBM (controlando taxa de aprendizado e número de árvores).
- **Métricas multiclasse obrigatórias:** não depender apenas de acurácia em classes desbalanceadas; reportar **F1-Macro**, **F1-Weighted**, **Precisão/Revocação por classe** e **Matriz de Confusão**.
- **Validação Cruzada (`cv=5`, estratificada no treino):** reportar sempre **média ± desvio padrão**; em caso de empate na média, preferir o modelo de **menor desvio padrão**.
- **Busca de hiperparâmetros:** usar `GridSearchCV` (ou equivalente) apenas dentro do conjunto de treino.
- **Interpretação:** importância de variável em árvores/florestas **não implica causalidade** (e atributos correlacionados dividem importância entre si).

---

## 4. Regras para Jupyter Notebooks (`.ipynb`) e Código

### 4.1. Organização e Nomenclatura
- Todos os notebooks ficam em `notebooks/` com **numeração sequencial** refletindo o fluxo da disciplina e **responsabilidade única** por arquivo:
  - `01_consolidacao_e_split.ipynb`
  - `02_eda_treino.ipynb`
  - `03_preparacao_e_baseline.ipynb`
  - `modelos/01_modelos_lineares.ipynb` *(e demais famílias em `modelos/`: Árvore de Decisão, Floresta Aleatória, Gradient Boosting — todos exclusivamente sobre o treino `2023–2024`)*
  - `05_avaliacao_final_teste.ipynb`
- Não misturar EDA, tuning de hiperparâmetros e avaliação final no teste no mesmo notebook.

### 4.2. Portabilidade Total (Autocontidos para Google Colab e Local)
- **Cada notebook deve ser 100% autocontido**, executando do início ao fim lendo diretamente as partições `healthbr-data/sih/rd/ano=YYYY/mes=MM/uf=TO/` (2023–2025) via `pyarrow` — sem depender de módulos em `src/`, arquivos intermediários em `data/processed/` ou pastas externas.
- A célula inicial de carga de cada notebook deve aplicar exatamente a mesma função determinística de consolidação (`consolidar_obitos_sih_to`), filtro `MORTE == 1`, conversão de ausentes disfarçados, cálculo de `IDADE_ANOS`, mapeamento de `CAPITULO_CID10` e **split temporal selado** (`Treino = 2023–2024`, `Teste = 2025`, com descarte imediato do teste nos notebooks `02`–`04`).

### 4.3. Reprodutibilidade e Execução Limpa
- **Regra do *"Restart & Run All"*:** todo notebook entregue ou commitado deve executar do início ao fim em um kernel limpo, com contagem sequencial (`[1], [2], [3]...`), sem erros e sem depender de variáveis criadas fora de ordem.
- **Semente fixa:** definir `RANDOM_STATE = 42` no topo do notebook e propagar para todos os splits, folds e estimadores estocásticos.
- **Zero caminhos absolutos:** nunca escrever caminhos absolutos de máquina local (ex.: `/home/usuario/...` ou `C:\Users\...`) dentro de código ou notebooks.

### 4.4. Narrativa e Visualizações
- Todo notebook deve abrir com uma **célula Markdown de cabeçalho** informando: objetivo, fonte/partições consumidas, o que o notebook entrega e regras metodológicas aplicáveis.
- Cada gráfico ou tabela relevante deve ser acompanhado de uma **célula Markdown de interpretação** (o que se observa e que hipótese/decisão isso gera) — nunca deixar gráficos soltos sem leitura.
- Gráficos devem ter título claro, rótulos nos eixos, unidades e legenda legível, ficando embutidos diretamente nas saídas do próprio notebook (sem exigir criação de pastas externas de imagens).
- Evitar outputs gigantes em células (não imprimir DataFrames inteiros sem `.head()`, nem logs extensos de treinamento) para manter os diffs de `.ipynb` legíveis no Git.

---

## 5. Governança de Dados, Arquivos e Git

- **Leitura somente leitura da fonte oficial:** acessar `SidneyBissoli/sih-rd` exclusivamente em modo leitura nas partições alvo (`uf=TO`, `2023–2025`), sem baixar o dataset completo.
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

1. Respeitei o isolamento do conjunto de teste (`2025` — zero *data snooping* e zero *data leakage*)?
2. Usei `RANDOM_STATE = 42`, projeção segura de colunas (sem `DIAGSEC*`/`CID_MORTE`/`PROC_*`) e `IDADE_ANOS` derivada de `COD_IDADE` + `IDADE`?
3. Se editei notebooks, as células rodam linearmente sem estado oculto, mantendo outputs leves e legíveis?
4. Atualizei a linha da sessão atual no `DIARIO.md` com **data, hora exata e `@usuario_github`**?
5. Se houve mudança estrutural relevante (novos notebooks, dependências ou decisões fechadas), sincronizei o `README.md`?
