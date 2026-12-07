# System Design — Predicao de Evasao Academica (UCI 697)

Arquitetura oficial do Trabalho Final de **Engenharia de Sistemas Inteligentes (CK0444)** estruturada em **4 vertentes independentes** para os **4 integrantes**, utilizando a base publica **UCI 697** (*Predict Students' Dropout and Academic Success*, 4.424 estudantes do ensino superior, 36 atributos + `Target`) com a stack travada em **DVC**, **MLflow** e **FastAPI**.

> **Status atual:** Partes 1 e 2 concluidas na `main` (PRs #1, #2 e #3); Partes 3 e 4 destravadas para implementacao paralela.
> **Racional oficial de recorte:** veja [racional-recorte.md](racional-recorte.md). (O levantamento anterior do INEP em [fontes-dados-inep.md](fontes-dados-inep.md) permanece apenas como referencia historica.)

---

## 1. Stack Oficial Travada

| Camada / Responsabilidade | Ferramenta Oficial | Vertentes Envolvidas |
|---------------------------|--------------------|----------------------|
| Gerenciamento de ambiente Python e lockfile | **uv** (`pyproject.toml` + `uv.lock`) | Todas (1 a 4) |
| Versionamento de dados e pipeline reprodutivel | **DVC** | Vertentes 1 e 2 |
| Rastreamento de experimentos, registro e empacotamento de modelos | **MLflow** | Vertente 3 |
| Servico de inferencia (API REST + Swagger UI) | **FastAPI** | Vertente 4 |

---

## 2. Arquitetura Geral (4 Vertentes com DVC, MLflow e FastAPI)

```mermaid
flowchart LR
    SRC[("UCI ML Repository (ID 697)\nPredict Students' Dropout\nand Academic Success")]

    subgraph M1["Modulo 1: Pipeline de Dados (DVC)"]
        V1["Vertente 1\nExtracao, Recorte &\nDVC Raw"]
        V2["Vertente 2\nLimpeza, Splits, EDA &\nDVC Processed"]
    end

    subgraph M2["Modulo 2: Pipeline de Modelos (MLflow)"]
        V3["Vertente 3\nExperimentacao, Campeao,\nSHAP & Binario"]
    end

    subgraph M3["Modulo 3: Modulo de Servico (FastAPI)"]
        V4["Vertente 4\nFastAPI, Testes &\nDemonstracao"]
    end

    SRC --> V1
    V1 -->|"Contrato 1 (DVC):\ndata/raw/data.csv.dvc +\nracional-recorte.md"| V2
    V2 -->|"Contrato 2 (DVC):\ndata/processed/*.parquet +\nfeature_schema.json"| V3
    V2 -->|"contracts/feature_schema.json"| V4
    V3 -->|"Contrato 3 (MLflow/Binario):\nmodel.joblib +\nmodel_metadata.json"| V4
```

---

## 3. Detalhamento das 4 Vertentes

### Vertente 1 — Extracao, Recorte e Versionamento Raw com DVC (`scripts/` — concluida)
- **Dono:** Integrante 1
- **Responsabilidade:** Extrair a base publica **UCI 697** sem alteracao do conteudo bruto, documentar o racional de recorte para a etapa seguinte e **versionar os dados brutos com DVC**.
- **Entregaveis:**
  - Script de extracao (`scripts/extract.py`) e gerador de manifesto (`scripts/manifest.py`).
  - Documento tecnico com o **racional de recorte de dados** ([racional-recorte.md](racional-recorte.md)): classificacao binaria (`Dropout` vs `Graduate`, excluindo `Enrolled`) e predicao apos o 1º semestre (removendo as 6 colunas do 2º semestre para evitar *data leakage*, restando 30 atributos).
  - **Versionamento DVC (`raw`):** `data/raw/data.csv.dvc` rastreado no Git e manifesto `data/manifests/raw_v1.0.0.json` com origem, filtros, contagens (`4424 x 37`) e checksum SHA-256. (Proximo refinamento opcional: adicionar `dvc.yaml`, `params.yaml` e remote DVC.)

### Vertente 2 — Limpeza, Feature Engineering, EDA e Versionamento Processed com DVC (`src/data_preparation/`)
- **Dono:** Integrante 2
- **Responsabilidade:** Conduzir EDA da base UCI 697, aplicar o recorte definido na Parte 1 (filtrar `Target` em `{Dropout, Graduate}` e remover as 6 colunas `Curricular units 2nd sem ...`), tratar tipos/codificacoes/outliers, gerar splits estratificados (treino/validacao/teste) sem *data leakage* e **versionar os dados tratados com DVC**.
- **Entregaveis:**
  - Notebook/relatorio de Analise Exploratoria de Dados (EDA).
  - Pipeline deterministico de limpeza e engenharia de features (`preprocess.py`) integrado ao fluxo DVC (`dvc.yaml`).
  - **Versionamento DVC (`processed`):** `data/processed/{train,val,test}.parquet` versionados via DVC, manifesto de linhagem `data/manifests/processed_vX.Y.Z.json` (vinculando `raw_v1.0.0.json`) e contrato `contracts/feature_schema.json` com os 30 atributos de entrada.

### Vertente 3 — Experimentacao, Modelo Campeao, MLflow e Geracao de Binario (`src/modeling/`)
- **Dono:** Integrante 3
- **Responsabilidade:** Consumir a versao congelada de `data/processed/{train,val,test}.parquet`, comparar sistematicamente modelos candidatos no **MLflow Tracking**, otimizar hiperparametros (e limiar de decisao) do modelo campeao, gerar analise de erros e interpretabilidade (SHAP / importancia de variaveis), registrar o modelo no **MLflow** e exportar o binario serializado pronto para a API.
- **Entregaveis:**
  - Pipeline de experimentos logando no **MLflow** parametros, metricas (F1, ROC-AUC, PR-AUC, Recall), tags com o hash/versao do dataset (`processed_v1.0.0.json`) e comparacao entre baseline e pelo menos 3 familias de modelos (ex.: Regressao Logistica, Random Forest, XGBoost/LightGBM).
  - Relatorio consolidado (`artifacts/experiment_report.json` + resumo em Markdown) e analise de erros/interpretabilidade (SHAP).
  - Script reprodutivel de treino final (`train_champion.py`) encapsulando pre-processamento + modelo em um unico `Pipeline`, gerando `artifacts/model.joblib` e `artifacts/model_metadata.json` (versao do modelo, `mlflow_run_id`, versao do dataset e schema ordenado de features).

### Vertente 4 — Modulo de Servico com FastAPI, Testes e Demonstracao (`src/serving_api/`)
- **Dono:** Integrante 4
- **Responsabilidade:** Encapsular o binario do modelo em uma API REST com **FastAPI**, validar requisicoes com Pydantic, garantir testes automatizados e conduzir a demonstracao ao vivo no dia 10/12.
- **Entregaveis:**
  - Servico **FastAPI** (executado com Uvicorn) expondo:
    - `GET /health` (status do servico, versao do modelo, `mlflow_run_id` e versao DVC dos dados de treino)
    - `POST /predict` (recebe o perfil do aluno ate o 1º semestre e retorna a classe prevista e a probabilidade de evasao)
    - `POST /predict/batch` (opcional para demonstracao em lote)
  - Documentacao interativa automatica via Swagger UI (`/docs`) e validacao de contratos com Pydantic alinhada ao `contracts/feature_schema.json`.
  - Testes automatizados de endpoint (`pytest` + `FastAPI TestClient`) e roteiro de demonstracao ao vivo.

---

## 4. Contratos e Fluxo Paralelo entre os 4 Integrantes

1. **Alinhamento inicial (concluido nas Partes 1 e 2):** Base oficial travada na **UCI 697** (4.424 alunos), recorte em `docs/racional-recorte.md` e contrato fechado em `contracts/feature_schema.json` (PR #3).
2. **Execucao paralela em branches proprias:**
   - `parte1-dados-raw` (Vertente 1 — DVC raw, concluida)
   - `feat/v2-data-preparation` (Vertente 2 — DVC processed + EDA, concluida no PR #3)
   - `feat/v3-modeling` (Vertente 3 — MLflow Tracking + Campeao + `model.joblib`)
   - `feat/v4-serving-api` (Vertente 4 — FastAPI com modelo dummy ate o binario real ficar pronto)
3. **Integracao antes de 08/12:** Executar `dvc repro` -> validar runs no MLflow -> exportar `artifacts/model.joblib` -> subir FastAPI e testar ponta a ponta.

---

## 5. Estrutura Planejada do Repositorio (para a fase de implementacao)

```text
tb-final-esi/
├── README.md
├── pyproject.toml              # Dependencias (runtime + dev) e config pytest gerenciados via uv
├── uv.lock                     # Lockfile deterministico de dependencias (uv sync)
├── .python-version             # Versao Python padrao do projeto (3.13)
├── dvc.yaml                    # Estagios reprodutiveis de dados (Vertentes 1 e 2)
├── params.yaml                 # Parametros de recorte, features e treino
├── scripts/
│   ├── extract.py              # Vertente 1: download da base UCI 697
│   └── manifest.py             # Vertente 1: geracao do manifesto raw
├── docs/
│   ├── racional-recorte.md     # Racional oficial de recorte (UCI 697)
│   ├── fontes-dados-inep.md    # Historico (levantamento anterior)
│   ├── propostas-problemas.md
│   ├── divisao-equipe.md
│   └── system-design.md
├── contracts/                  # feature_schema.json e contratos de API
├── data/
│   ├── manifests/              # Manifestos JSON de versao (rastreados no Git)
│   ├── raw/                    # Dados brutos versionados via DVC
│   └── processed/              # Dados tratados versionados via DVC
├── artifacts/                  # Relatorios de experimento e binario do modelo
├── notebooks/                  # EDA e analise de interpretabilidade
├── src/
│   ├── data_preparation/       # Vertente 2 (Limpeza, Splits Parquet, Contrato & EDA)
│   ├── modeling/               # Vertente 3 (MLflow Tracking, Campeao, SHAP & joblib)
│   └── serving_api/            # Vertente 4 (FastAPI + Pydantic + Demo)
└── tests/
```
