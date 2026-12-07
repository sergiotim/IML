# Óbito durante a internação no SUS do Tocantins

Trabalho prático de Machine Learning de Hugo, Sérgio e Weversson.

## O problema

Quando um adulto é internado pelo SUS no Tocantins, dá para estimar, com o que se sabe na admissão, o risco de ele morrer naquela internação? É uma classificação binária com classe rara (5,34% de óbitos no treino), e a maior dificuldade é separar o que já se sabe na entrada do que só é registrado depois.

A análise completa está no [RELATORIO.md](RELATORIO.md), e o registro das sessões de trabalho, no [DIARIO.md](DIARIO.md).

## Os dados

- **Fonte:** SIH-RD, do Sistema de Informações Hospitalares do SUS (DATASUS), na versão em Parquet do [healthbr-data](https://huggingface.co/datasets/SidneyBissoli/sih-rd). Cada linha é uma AIH (Autorização de Internação Hospitalar).
- **Recorte:** Tocantins, 2023 a 2025, adultos, sem obstetrícia, sem AIH de longa permanência e sem doação de órgãos.
- **Tamanho:** 311.014 AIHs e 113 colunas no download (18,3 MB); 183.141 AIHs depois do recorte. O modelo usa 11 variáveis.
- **Treino:** competências de 2023 e 2024, com 118.925 AIHs e 6.354 óbitos.
- **Teste:** competências de 2025, com 64.216 AIHs, usadas uma vez só, no notebook 05.

Os dados não ficam no Git; o notebook 00 baixa tudo. Nós baixamos em 06/12/2026. A fonte não guarda versões antigas, então um download futuro pode vir com revisões do Ministério da Saúde e mudar um pouco os números.

## Resultado principal

| Floresta aleatória | PR-AUC | ROC-AUC | Recall | Precisão |
| --- | ---: | ---: | ---: | ---: |
| Validação cruzada (2023 e 2024) | 0,290 | 0,877 | 80,0% | 17,9% |
| **Teste (2025)** | **0,294** | **0,877** | **83,0%** | **17,8%** |

PR-AUC é a área sob a curva de precisão e recall; um modelo que não aprendeu nada ficaria em 0,053 na validação e 0,056 no teste. Recall é a parte dos óbitos que o modelo sinaliza, e precisão é a parte dos sinalizados que de fato morreu, as duas no limiar de 0,0742.

## Como rodar

**Não é preciso rodar nada para ver os resultados:** os notebooks já estão salvos com as saídas.

É necessário ter Python 3.12 e Git.

**Windows (PowerShell)**

```powershell
git clone https://github.com/sergiotim/IML.git
cd IML
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

**Linux**

```bash
git clone https://github.com/sergiotim/IML.git
cd IML
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Abra o `.env` e preencha as três variáveis com os valores de leitura publicados no [card do dataset](https://huggingface.co/datasets/SidneyBissoli/sih-rd), na seção "Data access". Depois abra o Jupyter e execute os notebooks em ordem, do 00 ao 05:

```text
.venv\Scripts\python -m jupyterlab     (Windows)
.venv/bin/python -m jupyterlab         (Linux)
```

| Notebook | O que faz | Tempo em um i3 |
| --- | --- | --- |
| [00_download](notebooks/00_download.ipynb) | Baixa os dados, aplica o recorte e separa o teste | 15 s, mais cerca de 1 min de download |
| [01_exploracao](notebooks/01_exploracao.ipynb) | Explora o treino | 30 s |
| [02_preparacao](notebooks/02_preparacao.ipynb) | Define o preparo e mede cada conjunto de variáveis | 4 min |
| [03_modelos](notebooks/03_modelos.ipynb) | Compara os quatro modelos em configuração padrão | 2 min |
| [04_busca](notebooks/04_busca.ipynb) | Busca de hiperparâmetros, escolha do modelo e do limiar | **cerca de 1 h** |
| [05_avaliacao_final](notebooks/05_avaliacao_final.ipynb) | Avalia o modelo congelado no teste | 2 min |

Dois cuidados:

- **O 04 pode ser pulado.** O 05 só precisa dos dados do 00 e de `src/modelo_congelado.json`, que já está no repositório. Rodar o 04 regrava esse arquivo, e a versão que vale é a commitada. Para voltar a ela: `git restore src/modelo_congelado.json`.
- **O 05 não serve para ajustar o modelo.** Ele pode ser executado de novo para conferir os números, mas mudar o modelo ou o limiar depois de ver o resultado invalidaria o teste.

### No Google Colab

Este caminho não foi testado. Crie um notebook novo no Colab e rode tudo nele, na mesma sessão, porque cada notebook aberto em separado usa outra máquina, sem os dados baixados.

Primeira célula:

```text
!git clone https://github.com/sergiotim/IML.git
%cd IML/notebooks
!pip install -q python-dotenv "scikit-learn==1.9.1"
```

A versão do scikit-learn é fixa: o preparo usa uma opção do `TargetEncoder` que só existe a partir da 1.9, e o notebook 05 exige a mesma versão em que o modelo foi congelado.

Segunda célula, com os valores do card, para criar o `.env` na pasta `IML`:

```text
%%writefile /content/IML/.env
R2_ENDPOINT=
R2_ACCESS_KEY=
R2_SECRET_KEY=
```

Depois, uma célula por notebook, a partir do 00:

```text
%run 00_download.ipynb
```

## Estrutura de pastas

```text
IML/
├── README.md
├── RELATORIO.md              # a análise completa
├── DIARIO.md                 # registro das sessões de trabalho
├── requirements.txt          # versões fixadas
├── .env.example              # variáveis de acesso aos dados, sem valores
├── notebooks/                # 00 a 05, para executar em ordem
├── src/
│   ├── preparo.py            # funções usadas por mais de um notebook
│   └── modelo_congelado.json # modelo, hiperparâmetros e limiar fixados antes do teste
├── figuras/                  # gráficos do relatório
└── data/                     # criada pelo notebook 00, fora do Git
    ├── raw/
    └── processed/
```

## Integrantes

Hugo, Sérgio e Weversson.

A versão do Sérgio (@sergiotim), "Autópsia Reversa", usa a mesma base com outra pergunta e está na branch [`sergio-autopsia-reversa`](https://github.com/sergiotim/IML/tree/sergio-autopsia-reversa).

O projeto anterior do grupo, com dados de acidentes da Polícia Rodoviária Federal (PRF), está na branch [`legado`](https://github.com/sergiotim/IML/tree/legado).
