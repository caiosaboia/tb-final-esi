# Roteiro de Demonstracao e Arguicao Oral (10/12/2026)

Guia pratico para reproducao integral dos **3 Modulos Obrigatorios (Partes 1 a 4)**, colecao de requisicoes HTTP e roteiro rapido de 3 minutos para a disciplina **Engenharia de Sistemas Inteligentes (CK0444 — UFC)**.

> **Roteiro completo por integrante e banco de Q&A da banca:** veja [docs/roteiro-apresentacao.md](roteiro-apresentacao.md) para o roteiro cronometrado de 10–12 minutos dividido entre os 4 integrantes, banco com 12 perguntas e respostas provaveis da arguicao oral, checklist pre-apresentacao e plano B de contingencia.

---

## 1. Pre-requisitos e Ambiente (`uv`)

Na raiz do repositorio (`tb-final-esi`), com o **[uv](https://docs.astral.sh/uv/)** instalado (gerencia automaticamente Python `3.13` via `.python-version`, `.venv/` e todas as dependencias travadas em `uv.lock`):

```powershell
# Windows / Linux / macOS — sincroniza ambiente e dependencias (runtime + dev)
uv sync
```

*(Para instalar apenas dependencias de producao sem ferramentas de teste/notebook: `uv sync --no-dev`.)*

---

## 1.1 Execucao com Docker Compose (API + MLflow + Pipeline)

A aplicacao inteira pode ser demonstrada sem instalar Python localmente usando **Docker Compose** (3 servicos: `mlflow` como unico writer SQLite em `:5000`, `api` FastAPI em `:8000` e `pipeline` sob o profile `pipeline`):

```powershell
# 1. Subir MLflow Tracking/Registry UI (:5000) + API FastAPI e Dashboard 5 Abas (:8000)
docker compose up --build

# 2. (Opcional via CLI) Executar a pipeline completa em container gerando nova versao de dataset e modelo
docker compose --profile pipeline run --rm pipeline

# 3. Ou passando versao SemVer e seed explicitos:
docker compose --profile pipeline run --rm pipeline python -m src.pipeline.runner --dataset-version 1.1.0 --seed 42 --skip-extract
```

Com os containers ativos:

- **Dashboard Web Multi-Abas (5 Abas):** `http://127.0.0.1:8000/` (inclui a **Aba 5 — Pipeline & Versoes** para disparar `POST /api/pipeline/run`, acompanhar as 5 etapas ao vivo via `GET /api/pipeline/status`, recarregar o modelo via `POST /api/model/reload` e auditar versoes em `GET /api/versions`).
- **Swagger UI (`/docs`):** `http://127.0.0.1:8000/docs`
- **MLflow Tracking & Registry UI:** `http://127.0.0.1:5000/`

Para encerrar os containers ao fim da demonstracao:

```powershell
docker compose down
```

---

## 2. Reproducao Ponta a Ponta Local com `uv` (Partes 1 a 4)

Todos os comandos abaixo sao executados a partir da **raiz do repositorio** via `uv run`:

```powershell
# Parte 1 — Coleta da base bruta UCI 697 e manifesto SHA-256 da camada raw
uv run python scripts/extract.py
uv run python scripts/manifest.py

# Parte 2 — Limpeza, recorte anti-leakage (30 features ate o 1o sem., Dropout vs Graduate) e splits Parquet
uv run python src/data_preparation/preprocess.py
# (ou via DVC: uv run dvc repro)

# Parte 3 — Baseline, comparacao de 4 familias no MLflow, treino/tuning do campeao LightGBM e SHAP
uv run python -m src.modeling.baseline
uv run python -m src.modeling.experiments
uv run python -m src.modeling.train_champion
uv run python -m src.modeling.interpretability

# Suite completa de testes automatizados (Partes 2, 3 e 4)
uv run pytest -v

# Parte 4 — Subir o Modulo de Servico FastAPI (Uvicorn em http://127.0.0.1:8000)
uv run uvicorn src.serving_api.app:app --reload
```

### Interfaces locais disponiveis durante a apresentacao

- **Dashboard Web Multi-Abas (`GET /`):** `http://127.0.0.1:8000/`
  1. **Aba 1 — Visao Geral & Arquitetura:** resumo executivo do problema, KPIs reais (`GET /api/overview`) e arquitetura das 4 Partes (`uv` + `DVC` + `MLflow` + `FastAPI`).
  2. **Aba 2 — Dados, Recorte & EDA (Partes 1 e 2):** linhagem SHA-256 (`raw_v1.0.0.json` e `processed_v*.json`), splits estratificados (`2.541 / 544 / 545`), recorte anti-*data leakage* e achados da EDA (`93,67%` de evasao entre inadimplentes).
  3. **Aba 3 — Experimentos MLflow, Campeao & SHAP (Parte 3):** comparativo das 4 familias de modelos, matriz de confusao 2x2 no `test` (`TP=184, FP=26, TN=306, FN=29`) e imagem SHAP (`GET /api/artifacts/shap_summary.png`).
  4. **Aba 4 — Simulador ao Vivo (`/predict` & `/predict/batch` — Parte 4):** perfis reais de Alto Risco (`Dropout 99,87%`) e Baixo Risco (`Graduate 7,86%`), controles rapidos SHAP, editor JSON das 30 features e teste em lote (`POST /predict/batch`).
  5. **Aba 5 — Pipeline & Versoes (MLOps & Governanca):** execucao assincrona de nova versao da pipeline (`POST /api/pipeline/run`), monitoramento visual das 5 etapas (`extract` -> `preprocess` -> `experiments` -> `train_champion` -> `interpretability`) via `GET /api/pipeline/status`, hot-reload do modelo em memoria (`POST /api/model/reload`), link direto para o MLflow UI (`:5000`) e historico completo de datasets e modelos registrados (`GET /api/versions`).
- **Swagger UI (`GET /docs`):** `http://127.0.0.1:8000/docs`
- **Healthcheck (`GET /health`):** `http://127.0.0.1:8000/health`
- **Catalogo de Versoes (`GET /api/versions`) & Status da Pipeline (`GET /api/pipeline/status`):** `http://127.0.0.1:8000/api/versions` e `http://127.0.0.1:8000/api/pipeline/status`
- **MLflow Tracking & Registry UI (`http://127.0.0.1:5000/`):** ja sobe automaticamente no `docker compose up --build`, ou localmente em segundo terminal:
  ```powershell
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
  ```
  Acesse `http://127.0.0.1:5000/` para inspecionar o experimento `evasao-academica-uci697` e o modelo registrado `evasao-academica-champion`.

---

## 3. Exemplos Prontos de Requisicoes HTTP

Com o servidor `uv run uvicorn src.serving_api.app:app --reload` ativo em `http://127.0.0.1:8000`:

### 3.1 Windows PowerShell (`Invoke-RestMethod`)

#### A) Verificar saude e linhagem do modelo (`GET /health`)

```powershell
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/health" | ConvertTo-Json -Depth 4
```

#### B) Predicao unitaria — Perfil real de Alto Risco (`POST /predict`)

```powershell
$altoRisco = @{
  marital_status = 2
  application_mode = 39
  application_order = 1
  course = 9773
  daytime_evening_attendance = 1
  previous_qualification = 19
  previous_qualification_grade = 133.1
  nationality = 1
  mothers_qualification = 19
  fathers_qualification = 19
  mothers_occupation = 9
  fathers_occupation = 4
  admission_grade = 131.0
  displaced = 0
  educational_special_needs = 0
  debtor = 1
  tuition_fees_up_to_date = 0
  gender = 1
  scholarship_holder = 0
  age_at_enrollment = 42
  international = 0
  cu_1st_credited = 0
  cu_1st_enrolled = 4
  cu_1st_evaluations = 5
  cu_1st_approved = 0
  cu_1st_grade = 0.0
  cu_1st_without_evaluations = 0
  unemployment_rate = 13.9
  inflation_rate = -0.3
  gdp = 0.79
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict" `
  -ContentType "application/json" -Body $altoRisco | ConvertTo-Json
```

#### C) Predicao em lote — Alto Risco + Baixo Risco (`POST /predict/batch`)

```powershell
$lote = @{
  students = @(
    @{
      marital_status = 2; application_mode = 39; application_order = 1; course = 9773
      daytime_evening_attendance = 1; previous_qualification = 19; previous_qualification_grade = 133.1
      nationality = 1; mothers_qualification = 19; fathers_qualification = 19
      mothers_occupation = 9; fathers_occupation = 4; admission_grade = 131.0
      displaced = 0; educational_special_needs = 0; debtor = 1; tuition_fees_up_to_date = 0
      gender = 1; scholarship_holder = 0; age_at_enrollment = 42; international = 0
      cu_1st_credited = 0; cu_1st_enrolled = 4; cu_1st_evaluations = 5
      cu_1st_approved = 0; cu_1st_grade = 0.0; cu_1st_without_evaluations = 0
      unemployment_rate = 13.9; inflation_rate = -0.3; gdp = 0.79
    },
    @{
      marital_status = 1; application_mode = 43; application_order = 1; course = 9003
      daytime_evening_attendance = 1; previous_qualification = 1; previous_qualification_grade = 150.0
      nationality = 1; mothers_qualification = 2; fathers_qualification = 4
      mothers_occupation = 4; fathers_occupation = 1; admission_grade = 150.0
      displaced = 0; educational_special_needs = 0; debtor = 0; tuition_fees_up_to_date = 1
      gender = 1; scholarship_holder = 0; age_at_enrollment = 35; international = 0
      cu_1st_credited = 16; cu_1st_enrolled = 18; cu_1st_evaluations = 22
      cu_1st_approved = 18; cu_1st_grade = 11.67; cu_1st_without_evaluations = 0
      unemployment_rate = 15.5; inflation_rate = 2.8; gdp = -4.06
    }
  )
} | ConvertTo-Json -Depth 5

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict/batch" `
  -ContentType "application/json" -Body $lote | ConvertTo-Json -Depth 5
```

#### D) Versionamento, Pipeline & Hot-Reload (`GET /api/versions`, `POST /api/pipeline/run`, `GET /api/pipeline/status`, `POST /api/model/reload`)

```powershell
# Consultar catalogo de datasets (raw/processed) e versoes no MLflow Model Registry
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/versions" | ConvertTo-Json -Depth 5

# Disparar nova execucao assincrona da pipeline (retorna 202 Accepted)
$runReq = @{ dataset_version = "1.1.0"; seed = 42; skip_extract = $true } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/pipeline/run" `
  -ContentType "application/json" -Body $runReq | ConvertTo-Json -Depth 4

# Consultar progresso das 5 etapas
Invoke-RestMethod -Method Get -Uri "http://127.0.0.1:8000/api/pipeline/status" | ConvertTo-Json -Depth 4

# Recarregar modelo campeao em memoria sem reiniciar a API
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/model/reload" | ConvertTo-Json -Depth 4
```

---

### 3.2 `curl` (Bash / Git Bash / Linux / macOS — em PowerShell use `curl.exe`)

#### A) `GET /health`

```bash
curl.exe -s http://127.0.0.1:8000/health
```

#### B) `POST /predict` (Perfil Baixo Risco — `Graduate`)

```bash
curl.exe -s -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "marital_status": 1, "application_mode": 43, "application_order": 1, "course": 9003,
    "daytime_evening_attendance": 1, "previous_qualification": 1, "previous_qualification_grade": 150.0,
    "nationality": 1, "mothers_qualification": 2, "fathers_qualification": 4,
    "mothers_occupation": 4, "fathers_occupation": 1, "admission_grade": 150.0,
    "displaced": 0, "educational_special_needs": 0, "debtor": 0, "tuition_fees_up_to_date": 1,
    "gender": 1, "scholarship_holder": 0, "age_at_enrollment": 35, "international": 0,
    "cu_1st_credited": 16, "cu_1st_enrolled": 18, "cu_1st_evaluations": 22,
    "cu_1st_approved": 18, "cu_1st_grade": 11.67, "cu_1st_without_evaluations": 0,
    "unemployment_rate": 15.5, "inflation_rate": 2.8, "gdp": -4.06
  }'
```

#### C) `POST /predict/batch`

```bash
curl.exe -s -X POST "http://127.0.0.1:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "students": [
      {
        "marital_status": 2, "application_mode": 39, "application_order": 1, "course": 9773,
        "daytime_evening_attendance": 1, "previous_qualification": 19, "previous_qualification_grade": 133.1,
        "nationality": 1, "mothers_qualification": 19, "fathers_qualification": 19,
        "mothers_occupation": 9, "fathers_occupation": 4, "admission_grade": 131.0,
        "displaced": 0, "educational_special_needs": 0, "debtor": 1, "tuition_fees_up_to_date": 0,
        "gender": 1, "scholarship_holder": 0, "age_at_enrollment": 42, "international": 0,
        "cu_1st_credited": 0, "cu_1st_enrolled": 4, "cu_1st_evaluations": 5,
        "cu_1st_approved": 0, "cu_1st_grade": 0.0, "cu_1st_without_evaluations": 0,
        "unemployment_rate": 13.9, "inflation_rate": -0.3, "gdp": 0.79
      },
      {
        "marital_status": 1, "application_mode": 43, "application_order": 1, "course": 9003,
        "daytime_evening_attendance": 1, "previous_qualification": 1, "previous_qualification_grade": 150.0,
        "nationality": 1, "mothers_qualification": 2, "fathers_qualification": 4,
        "mothers_occupation": 4, "fathers_occupation": 1, "admission_grade": 150.0,
        "displaced": 0, "educational_special_needs": 0, "debtor": 0, "tuition_fees_up_to_date": 1,
        "gender": 1, "scholarship_holder": 0, "age_at_enrollment": 35, "international": 0,
        "cu_1st_credited": 16, "cu_1st_enrolled": 18, "cu_1st_evaluations": 22,
        "cu_1st_approved": 18, "cu_1st_grade": 11.67, "cu_1st_without_evaluations": 0,
        "unemployment_rate": 15.5, "inflation_rate": 2.8, "gdp": -4.06
      }
    ]
  }'
```

---

## 4. Roteiro Rapido de 3 Minutos (Resumo Executivo)

*(Para a apresentacao completa de 10–12 minutos com falas individuais dos 4 integrantes e 12 perguntas e respostas da arguicao, consulte [docs/roteiro-apresentacao.md](roteiro-apresentacao.md).)*

Sugestao de fluxo enxuto cobrindo os 3 modulos obrigatorios pelas 5 abas do Dashboard em `http://127.0.0.1:8000/`:

### Minuto 0:00 – 0:45 | Problema, Recorte Anti-Leakage e Pipeline de Dados (Abas 1 e 2 — Partes 1 e 2)
1. Contextualizar o problema: predicao precoce de evasao (`Dropout = 1` vs `Graduate = 0`) logo **apos o encerramento do 1º semestre** na base publica **UCI 697** (4.424 registros brutos).
2. Destacar as duas decisoes metodologicas centrais (`docs/racional-recorte.md`):
   - Exclusao de `Enrolled` (alunos sem desfecho consolidado) -> restam **3.630** alunos concluidos/evadidos.
   - Remocao das **6 colunas do 2º semestre** para eliminar *data leakage* temporal -> contrato fechado em **30 features** (`contracts/feature_schema.json`), versionado com DVC e manifestos SHA-256 (`raw_v1.0.0.json` -> `processed_v1.0.0.json`).

### Minuto 0:45 – 1:45 | Experimentacao MLflow, Campeao LightGBM e Interpretabilidade SHAP (Aba 3 — Parte 3)
1. Mostrar no **MLflow UI** (`http://127.0.0.1:5000`) ou em `artifacts/experiment_report.json` a comparacao justa das 4 familias (`LogisticRegression`, `RandomForest`, `XGBoost`, `LightGBM`) usando `Pipeline` unico (`ColumnTransformer` ajustado exclusivamente em `train`).
2. Destacar o campeao **LightGBM v1.0.0** (`artifacts/model_metadata.json`):
   - Tuning e calibracao de limiar feitos apenas em `val` (`decision_threshold = 0.55`).
   - Avaliacao unica no split `test` (`n = 545`): **F1 = 0.8700**, **ROC-AUC = 0.9529**, **PR-AUC = 0.9447**, **Accuracy = 0.8991**.
3. Abrir `artifacts/shap_summary.png` e `artifacts/error_analysis.md`: mostrar as **Top 5 features SHAP** (`cu_1st_approved`, `tuition_fees_up_to_date`, `cu_1st_enrolled`, `cu_1st_grade`, `scholarship_holder`) e explicar falsos positivos (alunos vulneraveis no 1º semestre que se recuperaram).

### Minuto 1:45 – 3:00 | Demonstracao ao Vivo da API FastAPI e Validacao Estrita (Aba 4 e `/docs` — Parte 4)
1. Abrir a **Aba 4 — Simulador ao Vivo** em `http://127.0.0.1:8000/` (`GET /`):
   - Apontar no Header fixo o badge ao vivo de `GET /health` exibindo `status: ok`, `lightgbm`, `v1.0.0`, `decision_threshold: 0.55` e `mlflow_run_id`.
   - Clicar em **"Alto Risco — Dropout"** -> probabilidade ~99.87%, classe `Dropout`, badge vermelho `Risco alto`.
   - Clicar em **"Baixo Risco — Graduate"** -> probabilidade ~7.86%, classe `Graduate`, badge verde `Risco baixo`.
   - Alterar ao vivo `cu_1st_approved` (SHAP #1) e `tuition_fees_up_to_date` (SHAP #2) e clicar em **Calcular Risco de Evasao**, seguido do botao de **teste em lote (`POST /predict/batch`)** para demonstrar os dois perfis processados juntos.
2. Abrir a **Aba 5 — Pipeline & Versoes** e o **Swagger UI (`/docs`)**:
   - Mostrar o historico auditavel de datasets (`raw_v*.json`, `processed_v*.json`) e de modelos no MLflow Registry (`evasao-academica-champion v1, v2, ...`), o fluxo explicito das 5 etapas (`POST /api/pipeline/run` + `GET /api/pipeline/status`) e o hot-reload (`POST /api/model/reload`).
   - No `/docs`, mostrar o schema Pydantic v2 estrito (`StudentFeatures` com 30 campos, `extra="forbid"`, limites de dominio), tolerancia a falhas (modo `degraded` em `/health` + HTTP `503` orientativo se `model.joblib` estiver ausente) e a suite automatizada completa (`48+` testes passando no `pytest`).
