# Dicionário de Variáveis — SIH-SUS / AIH Reduzida (`SidneyBissoli/sih-rd`)

**Dataset:** [`SidneyBissoli/sih-rd`](https://huggingface.co/datasets/SidneyBissoli/sih-rd) (projeto `healthbr-data` — microdados de internações hospitalares do DATASUS / SIH-SUS em Apache Parquet particionado por `ano/mes/uf`)  
**Recorte do Projeto IML ("Autópsia Reversa no SUS"):** Tocantins (`uf=TO`), anos **2023, 2024 e 2025** (esquema moderno de **113 colunas**, diagnósticos em **CID-10**).

> **Transparência de fontes:** as Seções 1 e 2 consolidam exatamente o que consta nas fontes do caderno **`ML 2026/2`** (página do dataset `SidneyBissoli/sih-rd` e nota *Autópsia Reversa SUS*). As Seções 3 e 4 trazem o complemento técnico oficial do layout DATASUS/SIH-SUS (códigos válidos e capítulos da CID-10) e o inventário real das **113 colunas** verificado diretamente no esquema Parquet de `uf=TO` (2023–2025).

---

## 1. Regras Gerais de Formato e Esquema (`ML 2026/2`)

- **Armazenamento original:** todas as 113 colunas vêm armazenadas como **`string`** no Parquet para preservar zeros à esquerda e o formato bruto do Ministério da Saúde. Campos numéricos (`IDADE`, `DIAS_PERM`, `UTI_MES_TO`, `MORTE`, `MES_CMPT`, `ANO_CMPT`, `VAL_TOT`) e datas devem ser convertidos explicitamente após limpeza de espaços.
- **Datas:** na era moderna (a partir de 1998), seguem o formato **`YYYYMMDD`** (8 dígitos); na era legada (1992–1997), `YYMMDD` (6 dígitos).
- **Diagnósticos (CID):** utilizam **CID-10** (3 a 4 caracteres) a partir de 1998 (CID-9 de 6 caracteres entre 1992 e 1997).
- **Procedimentos (SIGTAP):** códigos **SIGTAP** de **10 dígitos** a partir do esquema de 2008–2010.
- **Submódulo complementar:** atos profissionais detalhados existem em `sih-sp`, relacionáveis via `SP_NAIH = N_AIH`.

---

## 2. Colunas Documentadas nas Fontes do Caderno `ML 2026/2`

### 2.1. As 22 Colunas Principais da Página `SidneyBissoli/sih-rd`

| Coluna | Descrição / Significado | Tipo na Origem → Tipo Analítico | Códigos / Formato Documentados no `ML 2026/2` | Papel no Projeto IML |
| :--- | :--- | :--- | :--- | :--- |
| **`MORTE`** | Óbito durante a internação | `string` → binária / filtro | `0` = não; `1` = sim | **Filtro populacional (`MORTE == 1`); excluída de `X`** |
| **`DIAG_PRINC`** | Diagnóstico principal da internação | `string` → categórica nominal | Códigos **CID-10** (3 a 4 caracteres, desde 1998) | **Origem do alvo `y = CAPITULO_CID10`; excluída de `X`** |
| **`DIAGSEC1` a `DIAGSEC9`** | Diagnósticos secundários (esquema 2014–2026) | `string` → categórica nominal | Códigos **CID-10** (3 a 4 caracteres) | **Proibida em `X` (*data leakage*)** |
| **`PROC_REA`** | Procedimento realizado na internação | `string` → categórica nominal | Código **SIGTAP** (10 dígitos) | **Proibida em `X` (*data leakage*)** |
| **`IDADE`** | Idade do paciente *(ver `COD_IDADE` na Seção 3)* | `string` → numérica | Valor numérico *(combinar com `COD_IDADE` → `IDADE_ANOS`)* | **Derivação de `IDADE_ANOS` (`X`)** |
| **`SEXO`** | Sexo do paciente | `string` → categórica nominal | `1` = masculino; `3` = feminino | **Entrada `X`** |
| **`RACA_COR`** | Raça/cor do paciente (desde 2008–2010) | `string` → categórica nominal | Códigos numéricos *(ver tabela oficial na Seção 3)* | **Entrada `X`** |
| **`CAR_INT`** | Caráter/tipo da internação | `string` → categórica nominal | Urgência vs. eletiva e acidentes *(ver Seção 3)* | **Entrada `X`** |
| **`COMPLEX`** | Nível de complexidade da internação | `string` → categórica ordinal | Média vs. alta complexidade *(ver Seção 3)* | **Entrada `X`** |
| **`DIAS_PERM`** | Tempo de permanência hospitalar em dias | `string` → numérica discreta | Contagem em dias (`0` = óbito no mesmo dia da admissão) | **Entrada `X`** |
| **`MES_CMPT`** | Mês de competência do processamento | `string` → discreta / cíclica | `1` a `12` | **Entrada `X`** |
| **`ANO_CMPT`** | Ano de competência do processamento | `string` → temporal | Ano com 4 dígitos (`2023`, `2024`, `2025`) | **Split temporal (`2023–2024` treino / `2025` teste)** |
| **`UF_ZI`** | Código da UF / órgão gestor do processamento | `string` → código administrativo | Código do gestor (no TO, dominante `170000` = estadual) | **Excluída de `X`** |
| **`MUNIC_MOV`** | Município do estabelecimento de internação | `string` → categórica nominal | Código **IBGE** (6 dígitos) do município hospitalar | **Entrada `X`** |
| **`MUNIC_RES`** | Município de residência do paciente | `string` → categórica nominal | Código **IBGE** (6 dígitos) | Não utilizada no escopo inicial |
| **`N_AIH`** | Número da AIH (identificador da internação) | `string` → identificador | Chave única (cruza com `sih-sp` via `SP_NAIH`) | **Somente auditoria de unicidade/overlap; fora de `X`** |
| **`CNES`** | Código do estabelecimento de saúde (desde 2004) | `string` → identificador | Código **CNES** do hospital | **Proibida como numérica / fora de `X`** |
| **`CEP`** | CEP de residência do paciente | `string` → identificador | Código postal do paciente | **Proibida como numérica / fora de `X`** |
| **`NASC`** | Data de nascimento do paciente | `string` → data | `YYYYMMDD` (8 dígitos) | Não utilizada (substituída por `IDADE_ANOS`) |
| **`DT_INTER`** | Data de internação (admissão) | `string` → data | `YYYYMMDD` (8 dígitos) | Não utilizada diretamente |
| **`DT_SAIDA`** | Data de saída (alta ou óbito) | `string` → data | `YYYYMMDD` (8 dígitos) | Não utilizada diretamente |
| **`VAL_TOT`** | Valor total pago da internação (R\$) | `string` → numérica contínua | Valor monetário em reais | Fora de `X` (variável financeira pós-faturamento) |

### 2.2. Colunas Adicionais Citadas na Nota *Autópsia Reversa SUS* (`ML 2026/2`)

| Coluna | Descrição / Significado | Tipo na Origem → Tipo Analítico | Observação | Papel no Projeto IML |
| :--- | :--- | :--- | :--- | :--- |
| **`UTI_MES_TO`** | Total de diárias de UTI faturadas no mês | `string` → numérica discreta | `0` significa ausência de uso de UTI (não é ausente `NA`) | **Entrada `X`** |
| **`CID_MORTE`** | Código CID ligado diretamente à causa do óbito | `string` → categórica nominal | Vazamento direto do alvo | **Proibida em `X` (*data leakage*)** |
| **`PROC_SOLIC`** | Procedimento inicialmente solicitado na AIH | `string` → categórica nominal | Código SIGTAP fortemente ligado ao diagnóstico | **Proibida em `X` (*data leakage*)** |

---

## 3. Complemento Oficial DATASUS / SIH-SUS (Códigos Válidos e Domínio)

*(Tabelas oficiais do layout DATASUS/SIH-SUS para os campos cujos códigos detalhados não aparecem na página resumida do Hugging Face.)*

### 3.1. `COD_IDADE` — Unidade da Idade *(Crítica para Derivação de `IDADE_ANOS`)*
No SIH-SUS, **`IDADE` nunca deve ser usada isoladamente**, pois sua unidade depende de `COD_IDADE`:

| Código (`COD_IDADE`) | Unidade de `IDADE` | Conversão para `IDADE_ANOS` | Observação no Treino TO (`2023–2024`) |
| :---: | :--- | :--- | :--- |
| `1` | Horas | `IDADE / (24 * 365.25)` | `0` registros no treino TO |
| `2` | **Dias** (recém-nascidos) | `IDADE / 365.25` | `225` óbitos (`0` a `30` dias) |
| `3` | **Meses** (lactentes) | `IDADE / 12` | `90` óbitos (`1` a `11` meses) |
| `4` | **Anos** (`1` a `99`) | `IDADE` | `6.443` óbitos (`1` a `99` anos) |
| `5` | **Anos + 100** (centenários) | `IDADE + 100` (se `IDADE < 100`) | `59` óbitos (`100` a `115` anos; `IDADE` bruta = `0`–`15`) |

### 3.2. `SEXO`, `RACA_COR`, `CAR_INT`, `COMPLEX` e `IDENT`

| Variável | Códigos Oficiais (DATASUS / SIH-SUS) | Tratamento no Projeto IML |
| :--- | :--- | :--- |
| **`SEXO`** | `1` = Masculino; `3` = Feminino; `0` / `9` = Ignorado | Converter `0`, `9`, vazio → `NA` |
| **`RACA_COR`** | `01` = Branca; `02` = Preta; `03` = Parda; `04` = Amarela; `05` = Indígena; `99` = Sem informação / Ignorado | Converter `99`, `00`, `9`, `0`, vazio → `NA` |
| **`CAR_INT`** | `01` = Eletivo; `02` = Urgência; `03` = Acidente no local de trabalho; `04` = Acidente no trajeto ao trabalho; `05` = Outros acidentes de trânsito; `06` = Outras lesões/envenenamentos por agentes químicos ou físicos | Manter como categórica nominal |
| **`COMPLEX`** | `01` = Atenção Básica; `02` = Média Complexidade; `03` = Alta Complexidade | Variável ordinal (`02` < `03` no recorte observado) |
| **`IDENT`** | `1` = AIH Normal (principal); `5` = AIH de Longa Permanência (continuação) | Uso somente em auditoria estrutural |

### 3.3. Regra de Faturamento `UTI_MES_TO` vs. `DIAS_PERM`
No SIH-SUS, `DIAS_PERM` mede a diferença em dias entre `DT_SAIDA` e `DT_INTER` (logo, internação e óbito no mesmo dia resultam em `DIAS_PERM = 0`), enquanto `UTI_MES_TO` contabiliza **diárias faturadas de UTI** (incluindo fração do dia do óbito). Por isso, é esperado e clinicamente legítimo que `UTI_MES_TO` exceda `DIAS_PERM` em `+1` dia (observado em `928` registros do treino TO).

### 3.4. Mapeamento Oficial dos Capítulos da CID-10 (`DIAG_PRINC` → `CAPITULO_CID10`)
A extração do capítulo exige analisar **os 3 primeiros caracteres (`Letra + 2 dígitos`)**, pois as letras **`D`** e **`H`** dividem dois capítulos cada:

| Capítulo | Faixa CID-10 | Descrição Resumida |
| :---: | :---: | :--- |
| I | `A00–B99` | Algumas doenças infecciosas e parasitárias |
| II | **`C00–D48`** | Neoplasias (tumores) |
| III | **`D50–D89`** | Doenças do sangue e órgãos hematopoéticos |
| IV | `E00–E90` | Doenças endócrinas, nutricionais e metabólicas |
| V | `F00–F99` | Transtornos mentais e comportamentais |
| VI | `G00–G99` | Doenças do sistema nervoso |
| VII | **`H00–H59`** | Doenças do olho e anexos |
| VIII | **`H60–H95`** | Doenças do ouvido e da apófise mastoide |
| IX | `I00–I99` | Doenças do aparelho circulatório |
| X | `J00–J99` | Doenças do aparelho respiratório |
| XI | `K00–K93` | Doenças do aparelho digestivo |
| XII | `L00–L99` | Doenças da pele e do tecido subcutâneo |
| XIII | `M00–M99` | Doenças do sistema osteomuscular e tecido conjuntivo |
| XIV | `N00–N99` | Doenças do aparelho geniturinário |
| XV | `O00–O99` | Gravidez, parto e puerpério |
| XVI | `P00–P96` | Algumas afecções originadas no período perinatal |
| XVII | `Q00–Q99` | Malformações congênitas, deformidades e anomalias cromossômicas |
| XVIII | `R00–R99` | Sintomas, sinais e achados anormais (causas mal definidas) |
| XIX | `S00–T98` | Lesões, envenenamento e outras consequências de causas externas |
| XX | `V01–Y98` | Causas externas de morbidade e mortalidade |
| XXI | `Z00–Z99` | Fatores que influenciam o estado de saúde e contato com serviços |
| XXII | `U00–U99` | Códigos para propósitos especiais (ex.: COVID-19) |

### 3.5. Principais Códigos IBGE de `MUNIC_MOV` no Tocantins (Top 10 no Treino `2023–2024`)

| Código IBGE (6 dígitos) | Município (TO) | Óbitos no Treino (`2023–2024`) | Participação no Treino |
| :---: | :--- | :---: | :---: |
| `172100` | **Palmas** (Capital) | 2.767 | 40,59% |
| `170210` | **Araguaína** | 1.796 | 26,35% |
| `170950` | **Gurupi** | 797 | 11,69% |
| `171820` | **Porto Nacional** | 436 | 6,40% |
| `170255` | **Augustinópolis** | 293 | 4,30% |
| `171610` | **Paraíso do Tocantins** | 161 | 2,36% |
| `170930` | **Guaraí** | 112 | 1,64% |
| `171320` | **Miracema do Tocantins** | 76 | 1,11% |
| `170550` | **Colinas do Tocantins** | 73 | 1,07% |
| `172210` | **Xambioá** | 53 | 0,78% |

---

## 4. Inventário Completo das 113 Colunas do Esquema Moderno (Auditado no Parquet `uf=TO`)

Listagem integral das **113 colunas** presentes nas partições `healthbr-data/sih/rd/ano=2023..2025/mes=01..12/uf=TO/`, agrupadas por bloco funcional:

1. **Competência, Gestão e Identificação da AIH / Hospital (21 colunas):**  
   `UF_ZI`, `ANO_CMPT`, `MES_CMPT`, `N_AIH`, `IDENT`, `ESPEC`, `CGC_HOSP`, `CNES`, `CNPJ_MANT`, `MUNIC_MOV`, `NATUREZA`, `NAT_JUR`, `GESTAO`, `GESTOR_COD`, `GESTOR_TP`, `GESTOR_CPF`, `GESTOR_DT`, `CPF_AUT`, `SEQUENCIA`, `REMESSA`, `SEQ_AIH5`.
2. **Perfil Demográfico e Socioeconômico do Paciente (17 colunas):**  
   `NASC`, `COD_IDADE`, `IDADE`, `SEXO`, `RACA_COR`, `ETNIA`, `NACIONAL`, `MUNIC_RES`, `CEP`, `INSTRU`, `NUM_FILHOS`, `HOMONIMO`, `CBOR`, `CNAER`, `VINCPREV`, `CONTRACEP1`, `CONTRACEP2`.
3. **Datas, Permanência, UTI, UCI e Caráter/Desfecho da Internação (21 colunas):**  
   `DT_INTER`, `DT_SAIDA`, `DIAS_PERM`, `QT_DIARIAS`, `DIAR_ACOM`, `CAR_INT`, `COMPLEX`, `COBRANCA`, `MORTE`, `UTI_MES_IN`, `UTI_MES_AN`, `UTI_MES_AL`, `UTI_MES_TO`, `MARCA_UTI`, `UTI_INT_IN`, `UTI_INT_AN`, `UTI_INT_AL`, `UTI_INT_TO`, `MARCA_UCI`, `GESTRISCO`, `INSC_PN`.
4. **Diagnósticos, Procedimentos e Notificações Clínicas (28 colunas — *zona de vazamento se usadas em `X`*):**  
   `DIAG_PRINC`, `DIAG_SECUN`, `CID_MORTE`, `CID_ASSO`, `CID_NOTIF`, `DIAGSEC1`, `DIAGSEC2`, `DIAGSEC3`, `DIAGSEC4`, `DIAGSEC5`, `DIAGSEC6`, `DIAGSEC7`, `DIAGSEC8`, `DIAGSEC9`, `TPDISEC1`, `TPDISEC2`, `TPDISEC3`, `TPDISEC4`, `TPDISEC5`, `TPDISEC6`, `TPDISEC7`, `TPDISEC8`, `TPDISEC9`, `PROC_SOLIC`, `PROC_REA`, `IND_VDRL`, `INFEHOSP`, `NUM_PROC`.
5. **Valores Financeiros, Financiamento e Auditoria (26 colunas):**  
   `VAL_SH`, `VAL_SP`, `VAL_SADT`, `VAL_RN`, `VAL_ACOMP`, `VAL_ORTP`, `VAL_SANGUE`, `VAL_SADTSR`, `VAL_TRANSP`, `VAL_OBSANG`, `VAL_PED1AC`, `VAL_TOT`, `VAL_UTI`, `VAL_UCI`, `US_TOT`, `TOT_PT_SP`, `VAL_SH_FED`, `VAL_SP_FED`, `VAL_SH_GES`, `VAL_SP_GES`, `RUBRICA`, `FINANC`, `FAEC_TP`, `REGCT`, `AUD_JUST`, `SIS_JUST`.
