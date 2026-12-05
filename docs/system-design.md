# System Design — Predicao de Evasao Academica (UCI 697)

Arquitetura oficial do Trabalho Final de **Engenharia de Sistemas Inteligentes (CK0444)** estruturada em **5 vertentes independentes** para os **5 integrantes**, utilizando a base publica **UCI 697** (*Predict Students' Dropout and Academic Success*, 4.424 estudantes do ensino superior, 36 atributos + `Target`) com a stack travada em **DVC**, **MLflow** e **FastAPI**.

> **Status atual:** Parte 1 concluida e integrada na `main` (`scripts/extract.py`, `scripts/manifest.py`, `data/raw/data.csv.dvc`, `data/manifests/raw_v1.0.0.json` e `docs/racional-recorte.md`).
> **Racional oficial de recorte:** veja [racional-recorte.md](racional-recorte.md). (O levantamento anterior do INEP em [fontes-dados-inep.md](fontes-dados-inep.md) permanece apenas como referencia historica.)

---

## 1. Stack Oficial Travada

| Camada / Responsabilidade | Ferramenta Oficial | Vertentes Envolvidas |
|---------------------------|--------------------|----------------------|
| Versionamento de dados e pipeline reprodutivel | **DVC** | Vertentes 1 e 2 |
| Rastreamento de experimentos e registro de modelos | **MLflow** | Vertentes 3 e 4 |
| Servico de inferencia (API REST + Swagger UI) | **FastAPI** | Vertente 5 |

---

## 2. Arquitetura Geral (5 Vertentes com DVC, MLflow e FastAPI)

```mermaid
flowchart LR
    SRC[("UCI ML Repository (ID 697)\nPredict Students' Dropout\nand Academic Success")]

    subgraph M1["Modulo 1: Pipeline de Dados (DVC)"]
        V1["Vertente 1\nExtracao, Recorte &\nDVC Raw"]
        V2["Vertente 2\nLimpeza, Features, EDA &\nDVC Processed"]
    end

    subgraph M2["Modulo 2: Pipeline de Modelos (MLflow)"]
        V3["Vertente 3\nExperimentacao &\nMLflow Tracking"]
        V4["Vertente 4\nCampeao, MLflow Registry\n& Binario"]
    end

    subgraph M3["Modulo 3: Modulo de Servico (FastAPI)"]
        V5["Vertente 5\nFastAPI, Testes &\nDemonstracao"]
    end

    SRC --> V1
    V1 -->|"Contrato 1 (DVC):\ndata/raw/data.csv.dvc +\nracional-recorte.md"| V2
    V2 -->|"Contrato 2 (DVC):\ndata/processed/*.dvc +\nfeature_schema.json"| V3
    V2 -->|"data/processed/*.dvc"| V4
    V3 -->|"Contrato 3 (MLflow):\nruns comparativas +\nexperiment_report.json"| V4
    V4 -->|"Contrato 4 (MLflow/Binario):\nmodel.joblib +\nmodel_metadata.json"| V5
```

---

## 3. Detalhamento das 5 Vertentes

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

### Vertente 3 — Experimentacao e Selecao de Modelos com MLflow (`src/model_experiments/`)
- **Dono:** Integrante 3
- **Responsabilidade:** Consumir a versao congelada de `data/processed/` via DVC, definir metricas adequadas ao problema, construir baseline e comparar sistematicamente modelos candidatos usando **MLflow Tracking**.
- **Entregaveis:**
  - Pipeline de experimentos logando no **MLflow** parametros, metricas, tags com o hash/versao do dataset DVC e artefatos de avaliacao (matriz de confusao / curvas ROC-PR ou residuos).
  - Comparacao entre baseline e pelo menos 3 familias de modelos (ex.: Regressao Logistica/Ridge, Random Forest, XGBoost, LightGBM).
  - Relatorio consolidado (`artifacts/experiment_report.json` + resumo em Markdown) indicando o modelo campeao.

### Vertente 4 — Treino do Campeao, MLflow Registry e Geracao de Binario (`src/model_packaging/`)
- **Dono:** Integrante 4
- **Responsabilidade:** Otimizar hiperparametros (e limiar de decisao, se classificacao) do modelo campeao, gerar analise de erros e interpretabilidade (SHAP / importancia de variaveis), registrar o modelo no **MLflow** e exportar o binario pronto para o servico.
- **Entregaveis:**
  - Script reprodutivel de treino final (`train_champion.py`) encapsulando pre-processamento + modelo em um unico `Pipeline`.
  - Registro do modelo campeao no **MLflow** (com `run_id`, versao dos dados DVC e metricas finais no conjunto de teste).
  - Artefatos de entrega para a API: `artifacts/model.joblib` + `artifacts/model_metadata.json` (versao do modelo, `mlflow_run_id`, versao do dataset DVC e schema ordenado de features).

### Vertente 5 — Modulo de Servico com FastAPI, Testes e Demonstracao (`src/serving_api/`)
- **Dono:** Integrante 5
- **Responsabilidade:** Encapsular o binario do modelo em uma API REST com **FastAPI**, validar requisicoes com Pydantic, garantir testes automatizados e conduzir a demonstracao ao vivo no dia 10/12.
- **Entregaveis:**
  - Servico **FastAPI** (executado com Uvicorn) expondo:
    - `GET /health` (status do servico, versao do modelo, `mlflow_run_id` e versao DVC dos dados de treino)
    - `POST /predict` (recebe o perfil do aluno ate o 1º semestre e retorna a classe prevista e a probabilidade de evasao)
    - `POST /predict/batch` (opcional para demonstracao em lote)
  - Documentacao interativa automatica via Swagger UI (`/docs`) e validacao de contratos com Pydantic alinhada ao `feature_schema.json`.
  - Testes automatizados de endpoint (`pytest` + `FastAPI TestClient`) e roteiro de demonstracao ao vivo.

---

## 4. Contratos e Fluxo Paralelo entre os 5 Integrantes

1. **Alinhamento inicial (concluido na Parte 1):** Base oficial travada na **UCI 697** (4.424 alunos) com recorte documentado em `docs/racional-recorte.md`; proximo passo e fechar `contracts/feature_schema.json` na Parte 2.
2. **Execucao paralela em branches proprias:**
   - `feat/v1-data-ingestion` (Vertente 1 — DVC raw)
   - `feat/v2-data-preparation` (Vertente 2 — DVC processed)
   - `feat/v3-model-experiments` (Vertente 3 — MLflow Tracking)
   - `feat/v4-model-packaging` (Vertente 4 — MLflow Registry + binario)
   - `feat/v5-serving-api` (Vertente 5 — FastAPI com modelo dummy ate o binario real ficar pronto)
3. **Integracao antes de 08/12:** Executar `dvc repro` -> validar runs no MLflow -> exportar binario campeao -> subir FastAPI e testar ponta a ponta.

---

## 5. Estrutura Planejada do Repositorio (para a fase de implementacao)

```text
tb-final-esi/
├── README.md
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
│   ├── data_ingestion/         # Vertente 1 (INEP + DVC)
│   ├── data_preparation/       # Vertente 2 (EDA/Features + DVC)
│   ├── model_experiments/      # Vertente 3 (MLflow Tracking)
│   ├── model_packaging/        # Vertente 4 (MLflow Registry + joblib)
│   └── serving_api/            # Vertente 5 (FastAPI)
└── tests/
```
