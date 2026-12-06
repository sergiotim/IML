# Diário de Bordo — Projeto IML

Registro cronológico enxuto do desenvolvimento do projeto **"Perícia Reversa no IML"**.  
**Regra (ver [`AGENTS.md`](./AGENTS.md)):** cada sessão de trabalho com um agente corresponde a **uma única linha** na tabela abaixo (criada no primeiro prompt que mexer no repositório e complementada brevemente ao longo da mesma sessão; nunca apagar linhas de sessões anteriores).

| Data | Hora | Usuário (GitHub) | Etapa | Registro da Sessão |
| :--- | :---: | :--- | :--- | :--- |
| 2026-12-06 | 04:41 (-03) | `@sergiotim` | Definição, Consolidação e EDA | Definidos problema/pergunta ("Perícia Reversa": `mortos == 1` → `causa_acidente`), analisadas as 20 fontes do `ML 2026/2`, estruturados `README.md`/`DIARIO.md`/`AGENTS.md` (1 linha/sessão, CSVs versionados e notebooks 100% autocontidos para Colab sem `src/`/`data/`/`reports/`), e criados/executados `01_consolidacao_e_split.ipynb` (574.438 → 17.833 óbitos; split temporal 2023–2024 vs. 2025 com 0 overlap de `id`) e `02_eda_treino.ipynb` alinhado aos 8 passos e checklist do NotebookLM (`shape/dtypes/info/head/describe`, `idade == 0` MNAR, cercas de Tukey + 3 tipos de extremos, Anscombe, dispersão/hexbin, violin/boxplot, Pearson vs. Spearman, 3 testes de confundidores e 5 hipóteses refutáveis sobre os dados). |
