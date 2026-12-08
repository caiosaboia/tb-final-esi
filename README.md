# Trabalho Final — Engenharia de Sistemas Inteligentes (CK0444)

[![CI/CD](https://github.com/caiosaboia/tb-final-esi/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/caiosaboia/tb-final-esi/actions/workflows/ci-cd.yml)

Repositorio oficial do Trabalho Final da disciplina **Engenharia de Sistemas Inteligentes (CK0444)** — Universidade Federal do Ceara (UFC), semestre **2026-2**, Prof. Lincoln S. Rocha.

## Datas e Entregas

- **Envio do codigo-fonte via SIGAA:** ate 08/12/2026 (responsabilidade do lider do grupo).
- **Apresentacao, demonstracao e arguicao oral:** ate 10/12/2026 (avaliacao individual de todos os integrantes; nota ate 10 pontos).

## Arquitetura Obrigatoria (3 Modulos)

Conforme a especificacao da disciplina, o sistema implementado integra tres modulos:

1. **Modulo de Pipeline de Dados:** extracao, limpeza, tratamento, carga e recorte justificado dos dados para analise exploratoria e modelagem (com racional documentado para a arguicao).
2. **Modulo de Pipeline de Modelos:** experimentacao com modelos candidatos, selecao e treino do modelo campeao, e geracao do binario serializado.
3. **Modulo de Servico:** API que encapsula o binario do modelo treinado para inferencia, acompanhada de demonstracao funcional.

## Escopo, Base Oficial e Documentacao

- **Problema definido:** Predicao de Evasao Academica no Ensino Superior (classificacao binaria `Dropout` vs `Graduate` apos o 1º semestre) com a base **UCI 697** (*Predict Students' Dropout and Academic Success*, 4.424 alunos, 36 atributos + `Target`).
- **Stack oficial travada:** **uv** (gerenciamento de ambiente e dependencias via `pyproject.toml` + `uv.lock`), **DVC** (versionamento de dados), **MLflow** (experimentos e registro de modelos) e **FastAPI** (modulo de servico/API).

### Execucao com Docker Compose (API + MLflow + Pipeline)

Para subir toda a arquitetura em containers (**MLflow Tracking/Registry Server** como unico writer SQLite em `:5000` + **API FastAPI e Dashboard Web de 5 Abas** em `:8000`):

```bash
# Sobe o servidor MLflow (:5000, com healthcheck) e a API FastAPI (:8000)
docker compose up --build
```

Para executar a **pipeline MLOps ponta a ponta** (`extract` -> `preprocess` -> `experiments` -> `train_champion` -> `interpretability`) em container dedicado registrando uma nova versao de dataset e de modelo no MLflow Registry:

```bash
# Executa nova versao automatica (auto-bump minor, ex.: processed_v1.1.0.json + nova versao no Registry)
docker compose --profile pipeline run --rm pipeline

# Ou informando versao do dataset e seed explicitamente:
docker compose --profile pipeline run --rm pipeline python -m src.pipeline.runner --dataset-version 1.1.0 --seed 42 --skip-extract
```

Servicos e endpoints expostos com o Docker Compose ativo:

- `http://127.0.0.1:8000/` (`GET /`) — **Dashboard Web Multi-Abas de Demonstracao (5 abas)**, incluindo a **Aba 5 — Pipeline & Versoes** para disparar novas versoes via interface web, acompanhar as 5 etapas em tempo real e inspecionar o historico de datasets e modelos;
- `http://127.0.0.1:8000/docs` — Swagger UI interativo com todos os contratos Pydantic v2;
- `http://127.0.0.1:5000/` — **MLflow Tracking & Model Registry UI** (experimento `evasao-academica-uci697` e modelo registrado `evasao-academica-champion`);
- **Endpoints REST de Pipeline & Versionamento:**
  - `GET /api/versions` — catalogo consolidado de manifestos `raw_v*.json`, `processed_v*.json` e versoes registradas no MLflow Model Registry (`v1`, `v2`, ...);
  - `POST /api/pipeline/run` — dispara execucao assincrona das 5 etapas (`202 Accepted` / `409 Conflict` se ja em execucao) e recarrega o modelo automaticamente ao concluir;
  - `GET /api/pipeline/status` — estado ao vivo das 5 etapas (`idle`, `running`, `completed`, `failed`);
  - `POST /api/model/reload` — recarrega atomica e thread-safe `artifacts/model.joblib` e `artifacts/model_metadata.json` em memoria sem reiniciar o container.

### Como executar localmente com `uv` (Partes 1 a 4)

Na raiz do repositorio, com o **[uv](https://docs.astral.sh/uv/)** instalado, sincronize o ambiente em um comando:

```bash
uv sync
```

Em seguida, execute o pipeline completo:

```bash
# Parte 1 — Extracao da base bruta UCI 697 e manifesto SHA-256 (camada raw)
uv run python scripts/extract.py
uv run python scripts/manifest.py

# Parte 2 — Limpeza, recorte anti-leakage (30 features) e splits Parquet (camada processed)
uv run python src/data_preparation/preprocess.py
# (ou via DVC: uv run dvc repro)

# Parte 3 — Experimentos MLflow, treino do campeao LightGBM (model.joblib) e analise SHAP
uv run python -m src.modeling.experiments
uv run python -m src.modeling.train_champion
uv run python -m src.modeling.interpretability
# (ou todas as 5 etapas de uma vez via orquestrador explicito: uv run python -m src.pipeline.runner)

# Parte 4 — Subir a API FastAPI e o Dashboard Web Multi-Abas de demonstracao (http://127.0.0.1:8000)
uv run uvicorn src.serving_api.app:app --reload
```

Com a API em execucao (via Docker Compose ou Uvicorn local), acesse:

- `http://127.0.0.1:8000/` (`GET /`) — **Dashboard Web Multi-Abas de Demonstracao** com **5 abas** integradas:
  1. **Aba 1 — Visao Geral & Arquitetura** (resumo do problema, KPIs consolidados via `GET /api/overview` e diagrama das 4 Partes `uv` + `DVC` + `MLflow` + `FastAPI`);
  2. **Aba 2 — Dados, Recorte & EDA** (manifestos `raw_v1.0.0.json` e `processed_v*.json`, splits estratificados, recorte anti-*data leakage* e achados da EDA);
  3. **Aba 3 — Experimentos MLflow, Campeao & SHAP** (ranking das 4 familias, matriz de confusao 2x2 no `test` e grafico SHAP via `GET /api/artifacts/shap_summary.png`);
  4. **Aba 4 — Simulador ao Vivo (`/predict` & `/predict/batch`)** (perfis reais de Alto e Baixo Risco, controles rapidos das top features SHAP, editor JSON das 30 features e inferencia em lote);
  5. **Aba 5 — Pipeline & Versoes** (acionamento ao vivo de `POST /api/pipeline/run`, fluxo visual das 5 etapas com polling em `GET /api/pipeline/status`, reload sem downtime via `POST /api/model/reload`, link para MLflow UI `:5000` e tabelas de historico de datasets e do MLflow Model Registry via `GET /api/versions`).
- `http://127.0.0.1:8000/docs` — Swagger UI interativo.
- `http://127.0.0.1:8000/health` — status operacional, versao do dataset, `registry_version` e linhagem do modelo servido.
- `http://127.0.0.1:5000/` — MLflow Tracking & Model Registry UI (automatico no `docker compose up`).

Para executar toda a suite de testes automatizados (pipeline de dados, modelos, API FastAPI e E2E com Uvicorn real — tambem validada automaticamente no GitHub Actions em [ci-cd.yml](.github/workflows/ci-cd.yml)):

```bash
uv run pytest -v
```

O CSV bruto nao e versionado diretamente no Git; a rastreabilidade da camada `raw` esta em [data/raw/data.csv.dvc](data/raw/data.csv.dvc) e [data/manifests/raw_v1.0.0.json](data/manifests/raw_v1.0.0.json), e a da camada `processed` em [data/manifests/processed_v1.0.0.json](data/manifests/processed_v1.0.0.json) e [contracts/feature_schema.json](contracts/feature_schema.json).

### Documentacao

- [Roteiro Completo de Apresentacao e Arguicao Oral (10/12)](docs/roteiro-apresentacao.md) — roteiro cronometrado por integrante (Partes 1 a 4 com falas sugeridas apoiadas nas 4 abas do Dashboard), banco de 12 perguntas e respostas da arguicao oral, checklist pre-banca e plano B de contingencia.
- [Roteiro Tecnico de Demonstracao e Requisicoes HTTP (10/12)](docs/demo-roteiro.md) — passo a passo de reproducao ponta a ponta, exemplos `Invoke-RestMethod`/`curl` para `/health`, `/predict` e `/predict/batch`, e roteiro rapido de 3 minutos.
- [Racional de Recorte dos Dados (UCI 697)](docs/racional-recorte.md) — justificativa da base UCI 697, exclusao de `Enrolled` e remocao das 6 colunas do 2º semestre para evitar *data leakage*.
- [System Design (4 Vertentes + Versionamento)](docs/system-design.md) — arquitetura ponta a ponta para a base UCI 697, versionamento de dados em `raw` e `processed`, contratos e fluxo paralelo para 4 integrantes.
- [Divisao do Trabalho em 4 Partes](docs/divisao-equipe.md) — distribuicao equilibrada para os 4 integrantes, cobrindo os 3 modulos e a preparacao para a arguicao oral.
- [Pesquisa de Bases Publicas — Evasao Escolar](docs/pesquisa-evasao-escolar.md) — comparativo entre UCI, OULAD e INEP.
- [Fontes de Dados Oficiais — INEP (historico)](docs/fontes-dados-inep.md) — levantamento anterior mantido como referencia historica.
- [Propostas de Problemas de Machine Learning](docs/propostas-problemas.md) — historico das 5 opcoes avaliadas.

## Status das Entregas (4 Partes)

1. **Parte 1 (concluida — PR #1):** extracao da base UCI 697 (`scripts/extract.py`), manifesto `raw_v1.0.0.json`, `.dvc` e `docs/racional-recorte.md`.
2. **Parte 2 (concluida — PR #3):** EDA, limpeza/recorte (`Dropout` vs `Graduate`, 30 features sem 2º semestre), splits Parquet, `contracts/feature_schema.json`, manifesto `processed_v1.0.0.json` e `dvc.yaml`.
3. **Parte 3 (concluida — PR #5):** experimentacao comparativa no MLflow (4 familias), selecao e tuning do modelo campeao LightGBM (`threshold = 0.55`, `F1 = 0.8700` no `test`), analise de erros/SHAP (`artifacts/shap_summary.png`, `artifacts/error_analysis.md`) e exportacao do binario (`artifacts/model.joblib` + `artifacts/model_metadata.json`).
4. **Parte 4 (concluida — PRs #6, #7 e Docker/Versionamento):** API REST em FastAPI (`/health`, `/predict`, `/predict/batch`, `/api/overview`, `/api/artifacts/shap_summary.png`, `/api/versions`, `/api/pipeline/run`, `/api/pipeline/status`, `/api/model/reload`, `/docs`), Dashboard Web Multi-Abas (5 abas) em `GET /`, empacotamento completo com `Dockerfile` + `docker-compose.yml` (3 servicos: `mlflow`, `api`, `pipeline`), validacao Pydantic estrita, modo degradado, testes automatizados e roteiros de demonstracao e apresentacao (`docs/demo-roteiro.md` e `docs/roteiro-apresentacao.md`).
