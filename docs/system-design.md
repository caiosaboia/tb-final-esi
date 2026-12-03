# System Design — Predicao de Evasao / Abandono Escolar (INEP)

Arquitetura inicial do Trabalho Final de **Engenharia de Sistemas Inteligentes (CK0444)** estruturada em **5 vertentes independentes** para os **5 integrantes**, utilizando a base publica do **INEP** (Censo Escolar + Indicadores de Rendimento / Taxa de Abandono) com **versionamento de dados** nas camadas de extracao e preparacao.

> **Status atual:** Apenas planejamento e definicao de contratos. Nenhuma implementacao de codigo foi iniciada ainda.
> **Links oficiais da base:** veja [fontes-dados-inep.md](fontes-dados-inep.md).

---

## 1. Arquitetura Geral (5 Vertentes + Versionamento de Dados)

```mermaid
flowchart LR
    SRC[("INEP / Base dos Dados\nCenso Escolar +\nTaxas de Rendimento")]

    subgraph M1["Modulo 1: Pipeline de Dados"]
        V1["Vertente 1\nExtracao, Recorte &\nVersionamento Raw"]
        V2["Vertente 2\nLimpeza, Features, EDA &\nVersionamento Processed"]
    end

    subgraph M2["Modulo 2: Pipeline de Modelos"]
        V3["Vertente 3\nExperimentacao &\nBenchmark"]
        V4["Vertente 4\nTreino Campeao &\nEmpacotamento"]
    end

    subgraph M3["Modulo 3: Modulo de Servico"]
        V5["Vertente 5\nAPI REST, Testes &\nDemonstracao"]
    end

    SRC --> V1
    V1 -->|"Contrato 1:\nraw vX.Y.Z (DVC/manifesto) +\nracional_recorte.md"| V2
    V2 -->|"Contrato 2:\nprocessed vX.Y.Z (DVC/manifesto) +\ntrain/val/test + feature_schema.json"| V3
    V2 -->|"processed vX.Y.Z"| V4
    V3 -->|"Contrato 3:\nexperiment_report.json\n(modelo campeao)"| V4
    V4 -->|"Contrato 4:\nmodel.joblib +\nmodel_metadata.json"| V5
```

---

## 2. Detalhamento das 5 Vertentes

### Vertente 1 — Extracao, Recorte e Versionamento de Dados Brutos (`src/data_ingestion/`)
- **Dono:** Integrante 1
- **Responsabilidade:** Extrair os dados oficiais do INEP (via download automatizado dos microdados/indicadores ou consulta SQL na Base dos Dados), aplicar o recorte geografico/temporal definido e **versionar os dados brutos (`raw`)**.
- **Entregaveis:**
  - Script configuravel de extracao (`extract.py` + `config.yaml`) referenciando os links oficiais em [fontes-dados-inep.md](fontes-dados-inep.md).
  - Documento tecnico com o **racional de recorte de dados** (justificativa da granularidade por escola devido a LGPD, recorte por UF/etapa e janela anual).
  - **Versionamento `raw`:** snapshot imutavel `data/raw/vX.Y.Z/` rastreado por ferramenta de versionamento de dados (ex.: DVC) + manifesto versionado no Git (`data/manifests/raw_vX.Y.Z.json` com origem, filtros, contagens e SHA-256).

### Vertente 2 — Limpeza, Engenharia de Features, EDA e Versionamento de Dados Tratados (`src/data_preparation/`)
- **Dono:** Integrante 2
- **Responsabilidade:** Realizar EDA dos dados brutos do INEP, cruzar tabelas (infraestrutura escolar + taxas de rendimento/abandono), tratar nulos/outliers, criar features, gerar splits cronologicos sem *data leakage* e **versionar os dados tratados (`processed`)**.
- **Entregaveis:**
  - Notebook/relatorio de Analise Exploratoria de Dados (EDA).
  - Pipeline deterministico de limpeza e engenharia de features (`preprocess.py`).
  - **Versionamento `processed`:** snapshot imutavel `data/processed/vX.Y.Z/` (`train/val/test.parquet`) rastreado por versionamento de dados (ex.: DVC) + manifesto de linhagem no Git (`data/manifests/processed_vX.Y.Z.json` ligando a versao `raw` de origem aos splits gerados) + `contracts/feature_schema.json`.

### Vertente 3 — Experimentacao e Selecao de Modelos Candidatos (`src/model_experiments/`)
- **Dono:** Integrante 3
- **Responsabilidade:** Consumir uma versao especifica de `processed` (ex.: `v1.0.0`), definir metricas adequadas ao objetivo (classificacao de alto risco ou regressao de taxa de abandono), construir baseline e comparar sistematicamente modelos candidatos.
- **Entregaveis:**
  - Protocolo de avaliacao e registro de experimentos (vinculando cada execucao a versao exata do dataset `processed`).
  - Comparacao entre baseline e pelo menos 3 familias de modelos (ex.: Logistic/Ridge Regression, Random Forest, XGBoost, LightGBM).
  - Relatorio consolidado (`artifacts/experiment_report.json` + resumo em Markdown) indicando o modelo campeao.

### Vertente 4 — Treino do Modelo Campeao, Otimizacao e Empacotamento (`src/model_packaging/`)
- **Dono:** Integrante 4
- **Responsabilidade:** Otimizar hiperparametros (e limiar de decisao, se classificacao) do modelo campeao, gerar analise de erros e interpretabilidade (SHAP / importancia de variaveis) e serializar o binario de producao.
- **Entregaveis:**
  - Script reprodutivel de treino final (`train_champion.py`) encapsulando pre-processamento + modelo em um unico `Pipeline`.
  - Analise de erros e interpretabilidade para apoiar a arguicao oral.
  - Artefatos versionados: `artifacts/model.joblib` + `artifacts/model_metadata.json` (versao do modelo, versao do dataset `processed` usado no treino, metricas no conjunto de teste e schema de entrada esperado).

### Vertente 5 — Modulo de Servico (API), Testes e Demonstracao (`src/serving_api/`)
- **Dono:** Integrante 5
- **Responsabilidade:** Encapsular o binario do modelo em uma API REST, validar requisicoes contra o contrato de features, testar o servico e preparar a demonstracao ao vivo para o dia 10/12.
- **Entregaveis:**
  - API REST (ex.: FastAPI) com:
    - `GET /health` (status da API, versao do modelo e versao dos dados de treino)
    - `POST /predict` (recebe indicadores da escola e retorna previsao de abandono / probabilidade de alto risco)
    - `POST /predict/batch` (opcional para demonstracao com multiplas escolas)
  - Validacao de entrada/saida (Pydantic) e testes automatizados (`tests/test_api.py`).
  - Roteiro e cliente de demonstracao ao vivo (Swagger UI / colecao HTTP / pagina simples).

---

## 3. Contratos e Fluxo Paralelo entre os 5 Integrantes

1. **Alinhamento inicial:** Confirmar recorte exato do INEP (ex.: escolas do Ceara/Nordeste, Ensino Medio, anos) e gerar um `feature_schema.json` + amostra mock de 20 escolas.
2. **Execucao paralela em branches proprias:**
   - `feat/v1-data-ingestion` (Vertente 1)
   - `feat/v2-data-preparation` (Vertente 2)
   - `feat/v3-model-experiments` (Vertente 3)
   - `feat/v4-model-packaging` (Vertente 4)
   - `feat/v5-serving-api` (Vertente 5 — pode iniciar com modelo dummy no mesmo contrato `model.joblib`)
3. **Integracao antes de 08/12:** Rodar o pipeline completo com versoes congeladas (`raw v1.0.0` -> `processed v1.0.0` -> `model v1.0.0`) e validar na API.

---

## 4. Estrutura Planejada do Repositorio (para a fase de implementacao)

```text
tb-final-esi/
├── README.md
├── docs/
│   ├── fontes-dados-inep.md
│   ├── propostas-problemas.md
│   ├── divisao-equipe.md
│   └── system-design.md
├── contracts/                  # feature_schema.json e contratos de API
├── data/
│   ├── manifests/              # Manifestos JSON de versao (rastreados no Git)
│   ├── raw/                    # Dados brutos versionados (DVC / fora do Git)
│   └── processed/              # Dados tratados versionados (DVC / fora do Git)
├── artifacts/                  # Relatorios de experimento e binario do modelo
├── notebooks/                  # EDA e analise de interpretabilidade
├── src/
│   ├── data_ingestion/         # Vertente 1
│   ├── data_preparation/       # Vertente 2
│   ├── model_experiments/      # Vertente 3
│   ├── model_packaging/        # Vertente 4
│   └── serving_api/            # Vertente 5
└── tests/
```
