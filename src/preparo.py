"""Funções usadas por mais de um notebook do projeto SIH-RD."""

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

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
