# System Design — Trabalho Final (CK0444)

Este documento define a arquitetura inicial do sistema de Machine Learning em **5 vertentes independentes**, projetadas para que os **5 integrantes** trabalhem em paralelo com fronteiras claras, contratos bem definidos e cobertura completa dos 3 modulos obrigatorios da disciplina.

> **Nota sobre o problema:** A arquitetura abaixo e agnostica ao problema escolhido dentre as [5 propostas](propostas-problemas.md) (usando Predicao de Mudanca de Software - PMS apenas como referencia ilustrativa nos exemplos de contrato). Assim que o grupo bater o martelo na proposta, basta preencher os campos especificos dos schemas.

---

## 1. Arquitetura Geral (5 Vertentes sobre os 3 Modulos)

```mermaid
flowchart LR
    subgraph M1["Modulo 1: Pipeline de Dados"]
        V1["Vertente 1\nExtracao & Recorte\n(raw)"]
        V2["Vertente 2\nLimpeza, Features & EDA\n(processed)"]
    end

    subgraph M2["Modulo 2: Pipeline de Modelos"]
        V3["Vertente 3\nExperimentacao &\nBenchmark"]
        V4["Vertente 4\nTreino Campeao &\nEmpacotamento"]
    end

    subgraph M3["Modulo 3: Modulo de Servico"]
        V5["Vertente 5\nAPI REST, Testes &\nDemonstracao"]
    end

    V1 -->|"Contrato 1:\ndata/raw/*.parquet +\nracional_recorte.md"| V2
    V2 -->|"Contrato 2:\ntrain/val/test.parquet +\nfeature_schema.json"| V3
    V2 -->|"train/val/test.parquet"| V4
    V3 -->|"Contrato 3:\nexperiment_report.json\n(modelo campeao)"| V4
    V4 -->|"Contrato 4:\nmodel.joblib +\nmodel_metadata.json"| V5
```

---

## 2. Detalhamento das 5 Vertentes

### Vertente 1 — Ingestao, Recorte e Carga Bruta (`src/data_ingestion/`)
- **Dono:** Integrante 1
- **Responsabilidade:** Conectar na fonte de dados (ex.: PyDriller/Git, API GitHub ou dataset publico), aplicar o recorte temporal/estrutural definido e salvar os dados brutos de forma reprodutivel.
- **Entregaveis:**
  - Script configuravel de extracao (`extract.py` + `config.yaml`).
  - Documento tecnico com o **racional de recorte de dados** (criterios de inclusao/exclusao, janelas temporais, justificativa para a arguicao).
  - Artefato de saida: `data/raw/dataset_raw.parquet` (ou CSV) + log de execucao com contagem de registros.

### Vertente 2 — Limpeza, Feature Engineering, EDA e Split (`src/data_preparation/`)
- **Dono:** Integrante 2
- **Responsabilidade:** Analisar estatisticamente os dados brutos, tratar inconsistencias, construir features e gerar os conjuntos de treino, validacao e teste sem *data leakage*.
- **Entregaveis:**
  - Notebook/relatorio de Analise Exploratoria de Dados (EDA).
  - Pipeline deterministico de limpeza e engenharia de features (`preprocess.py`).
  - Artefatos de saida: `data/processed/{train,val,test}.parquet` e `contracts/feature_schema.json` (nomes, tipos, faixas esperadas e descricao das features).

### Vertente 3 — Experimentacao e Selecao de Modelos Candidatos (`src/model_experiments/`)
- **Dono:** Integrante 3
- **Responsabilidade:** Definir o protocolo de avaliacao (metricas primarias/secundarias, validacao cruzada/temporal), construir baseline e comparar sistematicamente modelos candidatos.
- **Entregaveis:**
  - Pipeline de experimentos comparando baseline + pelo menos 3 familias de modelos (ex.: Logistic Regression, Random Forest, XGBoost/LightGBM).
  - Relatorio consolidado (`artifacts/experiment_report.json` e tabela comparativa em Markdown) justificando objetivamente qual familia teve melhor desempenho.

### Vertente 4 — Treino do Modelo Campeao, Otimizacao e Empacotamento (`src/model_packaging/`)
- **Dono:** Integrante 4
- **Responsabilidade:** Refinar o modelo vencedor (tuning de hiperparametros e calibracao/threshold), avaliar interpretabilidade/erros e gerar o binario pronto para producao.
- **Entregaveis:**
  - Script reprodutivel de treino final (`train_champion.py`) encapsulando pre-processador + modelo em um unico `Pipeline`.
  - Analise de erros e interpretabilidade (feature importance / SHAP) para apoiar a defesa oral.
  - Artefatos de saida: `artifacts/model.joblib` (binario serializado) + `artifacts/model_metadata.json` (versao, data de treino, metricas finais no conjunto de teste, lista ordenada de features esperadas).

### Vertente 5 — Servico de Inferencia (API) e Demonstracao (`src/serving_api/`)
- **Dono:** Integrante 5
- **Responsabilidade:** Encapsular o binario do modelo em uma API HTTP (ex.: FastAPI), validar requisicoes, testar contratos e preparar a demonstracao ao vivo.
- **Entregaveis:**
  - API REST com endpoints:
    - `GET /health` (status do servico e versao do modelo carregado)
    - `POST /predict` (predicao unitaria com score/probabilidade e classe)
    - `POST /predict/batch` (opcional, para demonstracao em lote)
  - Validacao de entrada/saida via schemas (Pydantic) alinhados ao `feature_schema.json`.
  - Testes automatizados de integracao (`tests/test_api.py`) + guia/cliente de demonstracao (Swagger UI, colecao HTTP ou tela simples).

---

## 3. Contratos de Interface entre Vertentes (Trabalho em Paralelo)

Para que ninguem fique bloqueado esperando a etapa anterior terminar:

1. **Dia 1 (Alinhamento):** O grupo escolhe o problema e define um `feature_schema.json` inicial + um pequeno arquivo de amostra (*mock*) com 20 linhas.
2. **Desenvolvimento Paralelo:**
   - Vertente 1 constroi a extracao real.
   - Vertente 2 desenvolve EDA e transformacoes sobre os primeiros recortes/amostra.
   - Vertentes 3 e 4 estruturam scripts de experimento e empacotamento usando o schema acordado.
   - Vertente 5 desenvolve a API e a demonstracao usando um modelo *dummy* (`DummyClassifier`) serializado no mesmo formato de contrato (`model.joblib` + `model_metadata.json`).
3. **Integracao Final (antes de 08/12):** Substituicao dos mocks pelos artefatos reais gerados de ponta a ponta.

---

## 4. Estrutura Planejada do Repositorio (a ser criada na fase de implementacao)

```text
tb-final-esi/
├── README.md
├── docs/
│   ├── propostas-problemas.md
│   ├── divisao-equipe.md
│   └── system-design.md
├── contracts/                  # Schemas acordados entre as 5 vertentes
├── data/                       # Dados raw e processed (fora do Git)
├── artifacts/                  # Relatorios de experimento e binario do modelo
├── notebooks/                  # EDA e analise de erros
├── src/
│   ├── data_ingestion/         # Vertente 1
│   ├── data_preparation/       # Vertente 2
│   ├── model_experiments/      # Vertente 3
│   ├── model_packaging/        # Vertente 4
│   └── serving_api/            # Vertente 5
└── tests/
```

---

## 5. Fluxo de Trabalho no GitHub (5 Integrantes)

- Branch principal protegida: `main`.
- Uma branch por vertente/feature:
  - `feat/v1-data-ingestion`
  - `feat/v2-data-preparation`
  - `feat/v3-model-experiments`
  - `feat/v4-model-packaging`
  - `feat/v5-serving-api`
- Integracao via Pull Request com revisao cruzada de pelo menos 1 colega (o que tambem ajuda todos a dominarem o projeto inteiro para a arguicao oral).
