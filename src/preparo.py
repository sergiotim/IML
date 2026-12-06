"""Funções usadas por mais de um notebook do projeto SIH-RD."""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

RANDOM_STATE = 42
UF = "TO"
ANOS_TREINO = (2023, 2024)
ANOS_TESTE = (2025,)

RAIZ = Path(__file__).resolve().parents[1]
DADOS_BRUTOS = RAIZ / "data" / "raw"
DADOS_PROCESSADOS = RAIZ / "data" / "processed"
FIGURAS = RAIZ / "figuras"

# Textos livres de auditoria: não são usados e AUD_JUST tem bytes que não são UTF-8 válido.
COLUNAS_TEXTO_LIVRE = ["AUD_JUST", "SIS_JUST"]

COLUNAS_DATA = ["NASC", "DT_INTER", "DT_SAIDA"]
COLUNAS_NUMERICAS = [
    "ANO_CMPT", "MES_CMPT", "IDADE", "MORTE", "DIAS_PERM", "QT_DIARIAS",
    "DIAR_ACOM", "NUM_FILHOS", "US_TOT",
]
PREFIXOS_NUMERICOS = ("VAL_", "UTI_")

# Grupos do SIGTAP (início de PROC_SOLIC) que ficam fora da população
PROC_OBSTETRICO = ("0310", "0411", "030310")  # parto, cirurgia obstétrica, tratamento na gestação e puerpério
PROC_DOACAO = ("0503", "0504")  # AIH aberta em nome de doador já falecido; não é uma internação

# Primeiro código de cada capítulo da CID-10, em ordem alfabética
CAPITULOS_CID = {
    "A00": "I. Infecciosas e parasitárias", "C00": "II. Neoplasias", "D50": "III. Sangue e imunidade",
    "E00": "IV. Endócrinas e nutricionais", "F00": "V. Transtornos mentais", "G00": "VI. Sistema nervoso",
    "H00": "VII. Olho", "H60": "VIII. Ouvido", "I00": "IX. Circulatório", "J00": "X. Respiratório",
    "K00": "XI. Digestivo", "L00": "XII. Pele", "M00": "XIII. Osteomuscular", "N00": "XIV. Geniturinário",
    "O00": "XV. Gravidez e parto", "P00": "XVI. Perinatais", "Q00": "XVII. Malformações",
    "R00": "XVIII. Sintomas e sinais", "S00": "XIX. Lesões e envenenamentos", "U00": "XXII. Códigos especiais",
    "V00": "XX. Causas externas", "Z00": "XXI. Contatos com serviços",
}

# Conjuntos de variáveis: A0 = seguro na entrada, A = principal, B = sensibilidade (com diagnóstico)
A0 = ["IDADE_ANOS", "SEXO", "RACA_COR", "ELETIVA", "CNES", "FORA_MUNICIPIO", "MES", "DIA_SEMANA", "FIM_SEMANA"]
A = A0 + ["PROC_SOLIC", "ESPEC"]
B = A + ["CID3", "CAPITULO"]

BINARIAS = ["ELETIVA", "FORA_MUNICIPIO", "FIM_SEMANA"]
CALENDARIO = ["MES", "DIA_SEMANA"]  # categorias no modelo linear, números nas árvores
ALTA_CARDINALIDADE = ["CNES", "PROC_SOLIC", "CID3"]
# Como codificar essas três colunas em cada tipo de modelo (experimento b do notebook 02)
CODIFICACAO = {"linear": "raros", "arvore": "alvo", "boosting": "raros"}

# Protocolo comum de validação cruzada, usado também dentro do TargetEncoder
CV = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)

SEM_INFORMACAO = "sem informação"
MIN_AIHS = 50  # categoria com menos AIHs que isso no fold de treino vai para o grupo dos raros

# Chave aproximada de pessoa: a base não tem identificador de paciente
PESSOA = ["CNES", "NASC", "SEXO", "CEP", "MUNIC_RES"]


def caminho_bruto(ano, mes):
    """Arquivo local de uma competência."""
    return DADOS_BRUTOS / f"sih_rd_{UF}_{ano}_{mes:02d}.parquet"


def carregar_bruto(anos):
    """Junta os 12 meses de cada ano, ainda com todas as colunas em texto."""
    meses = [
        pq.read_table(caminho_bruto(ano, mes), partitioning=None)
        .drop_columns(COLUNAS_TEXTO_LIVRE)
        .to_pandas()
        for ano in anos
        for mes in range(1, 13)
    ]
    return pd.concat(meses, ignore_index=True)


def idade_em_anos(idade, cod_idade):
    """Converte IDADE para anos. COD_IDADE: 2 = dias, 3 = meses, 4 = anos, 5 = 100 + IDADE anos."""
    return pd.Series(
        np.select(
            [cod_idade == "2", cod_idade == "3", cod_idade == "4", cod_idade == "5"],
            [idade / 365.25, idade / 12, idade, 100 + idade],
            default=np.nan,
        ),
        index=idade.index,
    )


def capitulo_cid(cid):
    """Capítulo da CID-10 a partir do código (3 ou 4 caracteres)."""
    inicios = np.array(list(CAPITULOS_CID))
    nomes = np.array(list(CAPITULOS_CID.values()))
    codigos = cid.str[:3].to_numpy(dtype=str)
    return pd.Series(nomes[np.searchsorted(inicios, codigos, side="right") - 1], index=cid.index)


def converter_tipos(df):
    """Converte datas e números e cria IDADE_ANOS. Códigos (CID, CNES, ESPEC...) seguem como texto."""
    df = df.copy()
    for coluna in COLUNAS_DATA:
        df[coluna] = pd.to_datetime(df[coluna], format="%Y%m%d")
    numericas = COLUNAS_NUMERICAS + [c for c in df.columns if c.startswith(PREFIXOS_NUMERICOS)]
    for coluna in numericas:
        df[coluna] = pd.to_numeric(df[coluna])
    df["IDADE_ANOS"] = idade_em_anos(df["IDADE"], df["COD_IDADE"])
    return df


def recortar_populacao(df, contar_obitos=False):
    """Aplica os filtros de população e devolve (dados, contagem após cada filtro).

    contar_obitos=True só pode ser usado no treino.
    """
    filtros = {
        "sem longa permanência (IDENT 5)": lambda d: d["IDENT"] != "5",
        "adultos (18+)": lambda d: d["IDADE_ANOS"] >= 18,
        "sem leito obstétrico (ESPEC 02)": lambda d: d["ESPEC"] != "02",
        "sem procedimento obstétrico (PROC_SOLIC)": lambda d: ~d["PROC_SOLIC"].str.startswith(PROC_OBSTETRICO),
        "sem doação de órgãos (PROC_SOLIC)": lambda d: ~d["PROC_SOLIC"].str.startswith(PROC_DOACAO),
    }

    def contar(etapa, d):
        linha = {"etapa": etapa, "linhas": len(d)}
        if contar_obitos:
            linha["obitos"] = int(d["MORTE"].sum())
        return linha

    contagem = [contar("todas as AIHs", df)]
    for etapa, filtro in filtros.items():
        df = df[filtro(df)]
        contagem.append(contar(etapa, df))
    return df.reset_index(drop=True), pd.DataFrame(contagem).set_index("etapa")


def criar_features(df):
    """Cria as variáveis do conjunto B (que contém A e A0). Cada linha usa só os próprios campos."""
    def codigo(coluna):
        return df[coluna].fillna("").str.strip().replace("", SEM_INFORMACAO)

    cid = codigo("DIAG_PRINC")
    tem_cid = cid != SEM_INFORMACAO
    dia_semana = df["DT_INTER"].dt.day_of_week  # 0 = segunda
    return pd.DataFrame({
        "IDADE_ANOS": df["IDADE_ANOS"],
        "SEXO": codigo("SEXO"),
        "RACA_COR": codigo("RACA_COR").replace("99", SEM_INFORMACAO),
        "ELETIVA": (df["CAR_INT"] == "01").astype(int),
        "CNES": codigo("CNES"),
        "FORA_MUNICIPIO": (df["MUNIC_RES"] != df["MUNIC_MOV"]).astype(int),
        "MES": df["DT_INTER"].dt.month,
        "DIA_SEMANA": dia_semana,
        "FIM_SEMANA": (dia_semana >= 5).astype(int),
        "PROC_SOLIC": codigo("PROC_SOLIC"),
        "ESPEC": codigo("ESPEC"),
        "CID3": cid.str[:3].where(tem_cid, SEM_INFORMACAO),
        "CAPITULO": capitulo_cid(cid).where(tem_cid, SEM_INFORMACAO),
    })


def montar_preparo(colunas, tipo, codificacao=None):
    """ColumnTransformer para uma lista de variáveis (A0, A ou B).

    tipo: "linear" (escala + one-hot), "arvore" (árvore e floresta: one-hot, sem escala) ou
          "boosting" (códigos inteiros, que o HistGradientBoosting trata como categorias).
    codificacao das colunas de alta cardinalidade: "raros" (agrupa as raras) ou "alvo" (TargetEncoder).
    Sem informar, usa a escolhida para o tipo em CODIFICACAO.
    """
    codificacao = codificacao or CODIFICACAO[tipo]
    numericas = ["IDADE_ANOS"] + ([] if tipo == "linear" else CALENDARIO)
    alta = [c for c in ALTA_CARDINALIDADE if c in colunas and codificacao == "alvo"]
    categoricas = [c for c in colunas if c not in numericas + BINARIAS + alta]

    if tipo == "boosting":  # máximo de 255 categorias por coluna; a desconhecida vira ausente
        categorias = OrdinalEncoder(min_frequency=MIN_AIHS, max_categories=255,
                                    handle_unknown="use_encoded_value", unknown_value=np.nan)
    else:  # a desconhecida entra no grupo dos raros
        categorias = OneHotEncoder(min_frequency=MIN_AIHS, handle_unknown="infrequent_if_exist")
    numeros = SimpleImputer(strategy="median")
    alvo = TargetEncoder(target_type="binary", cv=CV)
    if tipo == "linear":
        numeros = make_pipeline(numeros, StandardScaler())
        alvo = make_pipeline(alvo, StandardScaler())

    return ColumnTransformer([
        ("categorias", categorias, categoricas),  # primeiro, para o boosting achar as categorias pela posição
        ("alvo", alvo, alta),
        ("numeros", numeros, numericas),
        ("binarias", "passthrough", BINARIAS),
    ])


def montar_pipeline(modelo, colunas, tipo, codificacao=None):
    """Preparo + modelo. No boosting, informa quais colunas são categorias."""
    preparo = montar_preparo(colunas, tipo, codificacao)
    if tipo == "boosting":
        modelo.set_params(categorical_features=list(range(len(preparo.transformers[0][2]))))
    return make_pipeline(preparo, modelo)


def grupos_pessoa(df):
    """Número da pessoa de cada AIH, pela chave aproximada."""
    return df.groupby(PESSOA, dropna=False).ngroup()


def validar(pipeline, X, y, cv=CV, grupos=None):
    """Validação cruzada: média e desvio (dp) de PR-AUC e ROC-AUC nos folds, Brier médio e tempo total."""
    inicio = time.perf_counter()
    r = cross_validate(pipeline, X, y, cv=cv, groups=grupos, n_jobs=4, error_score="raise",
                       scoring={"pr_auc": "average_precision", "roc_auc": "roc_auc", "brier": "neg_brier_score"})
    return {
        "pr_auc": r["test_pr_auc"].mean(), "pr_auc_dp": r["test_pr_auc"].std(),
        "roc_auc": r["test_roc_auc"].mean(), "roc_auc_dp": r["test_roc_auc"].std(),
        "brier": -r["test_brier"].mean(), "segundos": time.perf_counter() - inicio,
    }
