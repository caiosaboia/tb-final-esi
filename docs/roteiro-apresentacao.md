# Roteiro Completo de Apresentacao e Arguicao Oral (10/12/2026)

Documento mestre de preparacao da equipe para a apresentacao, demonstracao funcional ao vivo e arguicao oral individual do Trabalho Final da disciplina **Engenharia de Sistemas Inteligentes (CK0444)** — Universidade Federal do Ceara (UFC), semestre **2026-2**, Prof. Lincoln S. Rocha.

Para exemplos completos de requisicoes HTTP (`Invoke-RestMethod` e `curl.exe`) e reproducao detalhada de todos os scripts, consulte tambem [docs/demo-roteiro.md](demo-roteiro.md).

---

## 1. Visao Geral da Apresentacao

- **Data da avaliacao:** ate 10/12/2026 (avaliacao individual de todos os 4 integrantes, valendo ate 10 pontos).
- **Duracao total recomendada:** **10 a 12 minutos** de exposicao integrada (**2,5 a 3 minutos por integrante**), seguidos da arguicao oral conduzida pelo professor.
- **Problema e escopo:** Predicao precoce de evasao academica no ensino superior (`Dropout = 1` vs `Graduate = 0`) imediatamente **apos o encerramento do 1o semestre**, utilizando a base publica **UCI 697** (*Predict Students' Dropout and Academic Success*).
- **Stack oficial integrada:** **uv** (`pyproject.toml` + `uv.lock`) + **DVC** (linhagem `raw` e `processed`) + **MLflow** (experimentos e registro do campeao) + **FastAPI** (API REST + Dashboard Web Multi-Abas).

### Comando unico de subida para a demonstracao

Na raiz do repositorio (`tb-final-esi`):

```powershell
uv sync
uv run uvicorn src.serving_api.app:app --reload
```

### Interfaces locais utilizadas na banca

1. **Dashboard Web Multi-Abas (`GET /`):** `http://127.0.0.1:8000/`
   - **Header fixo:** identificacao do projeto (UFC — CK0444), badge ao vivo de `GET /health` (`status`, modelo, versao, `decision_threshold`, `mlflow_run_id`) e atalho para `/docs`.
   - **Aba 1 — Visao Geral & Arquitetura:** resumo executivo do problema, KPIs reais carregados de `GET /api/overview` (`4.424` brutos -> `3.630` pos-recorte -> `30` features -> `F1 = 0.8700` e `ROC-AUC = 0.9529` no `test`) e diagrama das 4 Partes (`uv` + `DVC` + `MLflow` + `FastAPI`).
   - **Aba 2 — Dados, Recorte & EDA (Partes 1 e 2):** manifestos `raw_v1.0.0.json` e `processed_v1.0.0.json` (hashes SHA-256 e linhagem), distribuicao dos splits (`train=2.541`, `val=544`, `test=545`), recorte anti-*data leakage* e achado de `93,67%` de evasao entre inadimplentes.
   - **Aba 3 — Experimentos MLflow, Campeao & SHAP (Parte 3):** ranking comparativo das 4 familias de modelos, matriz de confusao 2x2 no `test` (`TP=184, FP=26, TN=306, FN=29`) e grafico real de importancia global carregado via `GET /api/artifacts/shap_summary.png`.
   - **Aba 4 — Simulador ao Vivo (`/predict` & `/predict/batch` — Parte 4):** perfis reais prontos (**Alto Risco — Dropout** e **Baixo Risco — Graduate**), controles rapidos das top 5 features SHAP + `age_at_enrollment`, editor JSON das 30 features, barra de probabilidade com marcador do limiar `0.55` e execucao em lote (`POST /predict/batch`).
2. **Swagger UI (`GET /docs`):** `http://127.0.0.1:8000/docs`
3. **Healthcheck JSON (`GET /health`):** `http://127.0.0.1:8000/health`
4. **MLflow Tracking UI (opcional, em segundo terminal):** `http://127.0.0.1:5000`
   ```powershell
   uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```

### Distribuicao de Tempo da Equipe

| Ordem | Integrante | Modulo / Escopo | Janela | Apoio Visual Principal |
| --- | --- | --- | --- | --- |
| 1 | **Integrante 1** | Parte 1 — Dados Brutos, Recorte & DVC Raw | `0:00 – 2:45` | Dashboard Abas 1 e 2 + `docs/racional-recorte.md` |
| 2 | **Integrante 2** | Parte 2 — Limpeza, Splits, Contrato & EDA | `2:45 – 5:30` | Dashboard Aba 2 + `notebooks/01_eda_uci697.ipynb` |
| 3 | **Integrante 3** | Parte 3 — Experimentos MLflow, LightGBM & SHAP | `5:30 – 8:30` | Dashboard Aba 3 (+ opcional MLflow UI `:5000`) |
| 4 | **Integrante 4** | Parte 4 — API FastAPI, Testes & Demo ao Vivo | `8:30 – 11:30` | Dashboard Aba 4 + `/docs` Swagger + `pytest` |

---

## 2. Roteiro Cronometrado por Integrante (4 Partes)

### 2.1 Integrante 1 (0:00 – 2:45) — Parte 1: Dados Brutos, Racional de Recorte e Camada Raw

#### O que mostrar na tela
1. Abrir `http://127.0.0.1:8000/` na **Aba 1 — Visao Geral & Arquitetura**: apontar o fluxo dos 3 modulos obrigatorios divididos nas 4 vertentes da equipe e os cards de KPIs (`4.424` registros brutos -> `3.630` no recorte binario -> `30` features).
2. Alternar para a **Aba 2 — Dados, Recorte & EDA**: apontar o card do manifesto `data/manifests/raw_v1.0.0.json` com o checksum SHA-256 (`a1b1a653...5b74801b`) e a rastreabilidade via `data/raw/data.csv.dvc`.
3. Ter aberto em aba/editor `docs/racional-recorte.md` para respaldar as duas regras de negocio do recorte.

#### Numeros e artefatos obrigatorios na fala
- Base oficial: **UCI 697** (*Predict Students' Dropout and Academic Success*), ensino superior portugues.
- Dimensao bruta intocada (`data/raw/data.csv`): **`4.424` linhas x `37` colunas** (`36` atributos preditores + coluna `Target`).
- Distribuicao original da coluna `Target` na camada `raw`: `Graduate = 2.209` (`49,93%`), `Dropout = 1.421` (`32,12%`) e `Enrolled = 794` (`17,95%`).
- Scripts de coleta e auditoria: `scripts/extract.py` (download deterministico da URL oficial da UCI sem alterar bytes) e `scripts/manifest.py` (gera `data/manifests/raw_v1.0.0.json` com SHA-256 `a1b1a6531bbb93a5c7fdf0093b47172776652a4ffb12342fb79655c85b74801b`).
- Versionamento de dados brutos fora do Git: ponteiro `data/raw/data.csv.dvc`.

#### Fala sugerida
> "Bom dia, professor. Nosso projeto aborda a predicao precoce de evasao academica no ensino superior logo apos o fechamento do 1o semestre, integrando Pipeline de Dados com DVC, Pipeline de Modelos com MLflow e Modulo de Servico com FastAPI, gerenciados de forma reprodutivel com `uv`.
>
> Eu sou responsavel pela Parte 1: ingestao da camada `raw`, versionamento inicial no DVC e definicao do racional de recorte em `docs/racional-recorte.md`. Escolhemos a base publica UCI 697, com `4.424` estudantes e `37` colunas (`36` atributos mais `Target`), coletada de modo integro por `scripts/extract.py` sem nenhuma modificacao no arquivo bruto. Como dados binarios e CSVs grandes nao devem poluir o Git, rastreamos o arquivo via `data/raw/data.csv.dvc` e registramos em `data/manifests/raw_v1.0.0.json` a origem, contagem exata `4.424 x 37` e o hash SHA-256.
>
> Na concepcao do problema, estabelecemos duas decisoes metodologicas documentadas para a etapa seguinte: primeiro, formular como classificacao binaria `Dropout` versus `Graduate`, removendo os `794` alunos `Enrolled` porque ainda estao cursando e representam dados censurados sem desfecho conhecido; segundo, fixar o ponto de predicao ao final do 1o semestre, descartando as `6` colunas do 2o semestre para impedir vazamento temporal (*data leakage*). Passo agora a palavra para a Parte 2, que materializa esse recorte e a EDA."

---

### 2.2 Integrante 2 (2:45 – 5:30) — Parte 2: Limpeza, Splits, Contrato de Features e EDA

#### O que mostrar na tela
1. Permanecer na **Aba 2 — Dados, Recorte & EDA** do Dashboard:
   - Mostrar o card `processed_v1.0.0.json` comprovando que o hash SHA-256 da entrada bate exatamente com o `raw_v1.0.0.json` da Parte 1.
   - Apontar as barras visuais de particionamento estratificado (`train = 2.541`, `val = 544`, `test = 545`, todos com taxa de `Dropout` em `~39,1%`).
   - Destacar o bloco de recorte anti-*leakage* e o destaque da EDA (`93,67%` de evasao entre inadimplentes).
2. Mostrar rapidamente `notebooks/01_eda_uci697.ipynb` (tabelas de auditoria das 6 colunas excluidas do 2o semestre e graficos conduzidos exclusivamente sobre `train.parquet`) e `contracts/feature_schema.json`.

#### Numeros e artefatos obrigatorios na fala
- Filtro binario (`Dropout = 1`, `Graduate = 0`, remocao de `794` `Enrolled`): **`4.424` -> `3.630` registros**.
- Remocao das **6 colunas do 2o semestre** (`Curricular units 2nd sem (credited/enrolled/evaluations/approved/grade/without evaluations)`): **`36` -> `30` features** (`13 numeric`, `9 categorical`, `8 binary`). Na auditoria da EDA, `Curricular units 2nd sem (approved)` teria correlacao `r = -0.6540` com `Dropout`, comprovando o vazamento temporal evitado.
- Deduplicacao preventiva **antes do split** por `subset=NOMES` (`keep="first"`): garante que dois vetores identicos de 30 features nunca caiam em splits distintos, mesmo com rotulo conflitante (`0` duplicatas removidas em `v1.0.0`, mantendo `3.630` linhas).
- Splits estratificados (`70% / 15% / 15%`, `seed = 42` em `params.yaml` e `dvc.yaml`):
  - `train.parquet`: **`2.541`** alunos (`995` Dropout / `1.546` Graduate -> **`39,16%`**)
  - `val.parquet`: **`544`** alunos (`213` Dropout / `331` Graduate -> **`39,15%`**)
  - `test.parquet`: **`545`** alunos (`213` Dropout / `332` Graduate -> **`39,08%`**)
- Pipeline *stateless* (`src/data_preparation/preprocess.py`): zero `fit` estatistico (sem scaler/encoder antes do split).
- Contrato formal entre equipes: `contracts/feature_schema.json` (nomes `snake_case`, tipos semanticos e `dtypes`).
- Achado principal da EDA em `train.parquet`: entre estudantes com mensalidades atrasadas (`tuition_fees_up_to_date = 0`), a taxa de evasao atinge **`93,67%`**, combinando vulnerabilidade financeira com baixa aprovacao no 1o semestre (`media de 2,55` aprovacoes nos evadidos contra `6,23` nos graduados na base bruta).

#### Fala sugerida
> "Dando continuidade na Parte 2, implementei o pipeline reprodutivel `src/data_preparation/preprocess.py`, orquestrado via `dvc.yaml` e parametrizado em `params.yaml`. Aplicamos apenas transformacoes sem estado estatistico: removemos a classe `Enrolled`, ficamos com `3.630` estudantes de desfecho consolidado e descartamos as `6` colunas do 2o semestre, fechando `30` features ate o 1o periodo. Tambem validamos ausencia total de `NaN` e executamos deduplicacao por `subset=NOMES` antes do particionamento, evitando contaminacao entre treino e teste ate em potenciais casos de rotulos conflitantes.
>
> Geramos os tres splits Parquet estratificados com `seed = 42`: `2.541` linhas no `train`, `544` no `val` e `545` no `test`, preservando a proporcao de `Dropout` em `39,1%` nos tres conjuntos. Toda a linhagem SHA-256 conectada ao `raw_v1.0.0.json` fica salva em `data/manifests/processed_v1.0.0.json`, e publicamos `contracts/feature_schema.json`, que serviu de contrato unico para a modelagem na Parte 3 e para o schema Pydantic na Parte 4.
>
> No notebook `notebooks/01_eda_uci697.ipynb`, fizemos a exploracao preditiva estritamente sobre `train.parquet` para nao vazar informacao de `val` e `test`. Dois sinais dominaram a evasao precoce: o numero de disciplinas aprovadas no 1o semestre e a adimplencia — alunos inadimplentes (`tuition_fees_up_to_date = 0`) apresentaram `93,67%` de evasao. Passo agora para a Parte 3, que mostra como os modelos capturaram esses padroes."

---

### 2.3 Integrante 3 (5:30 – 8:30) — Parte 3: Experimentacao MLflow, Campeao LightGBM e Interpretabilidade SHAP

#### O que mostrar na tela
1. Abrir a **Aba 3 — Experimentos MLflow, Campeao & SHAP** no Dashboard:
   - Apontar a tabela comparativa das 4 familias populada a partir de `artifacts/experiment_report.json`.
   - Destacar os cards de metricas finais do campeao `lightgbm` (`v1.0.0`) no conjunto `test` e a matriz de confusao visual 2x2 (`TP=184, FP=26, TN=306, FN=29` com `decision_threshold = 0.55`).
   - Explicar o grafico `shap_summary.png` renderizado ao vivo na propria aba via `GET /api/artifacts/shap_summary.png`.
2. *(Opcional, se aberto em `:5000`)* Alternar brevemente para o **MLflow UI** mostrando o experimento `evasao-academica-uci697`, as tags `dataset_train_sha256` e o modelo registrado `evasao-academica-champion`.

#### Numeros e artefatos obrigatorios na fala
- Pre-processamento encapsulado em `sklearn.pipeline.Pipeline` (`ColumnTransformer` ajustado exclusivamente em `X_train`): `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` nas `9` categoricas, `StandardScaler` apenas para modelo linear (`passthrough` nas arvores) nas `13` numericas e `passthrough` nas `8` binarias.
- Ranking das 4 familias em `val` (`limiar padrao = 0.50`, criterio primario `F1`, desempate `ROC-AUC` e `PR-AUC`, `artifacts/experiment_report.json`):
  1. **`lightgbm`**: `F1 = 0.8652` | `ROC-AUC = 0.9394` | `PR-AUC = 0.9356` | `Accuracy = 0.8952`
  2. **`xgboost`**: `F1 = 0.8605` | `ROC-AUC = 0.9389` | `PR-AUC = 0.9361` | `Accuracy = 0.8915`
  3. **`random_forest`**: `F1 = 0.8531` | `ROC-AUC = 0.9364` | `PR-AUC = 0.9279` | `Accuracy = 0.8860`
  4. **`logistic_regression`**: `F1 = 0.8493` | `ROC-AUC = 0.9445` | `PR-AUC = 0.9427` | `Accuracy = 0.8787`
- Tuning do campeao `lightgbm` e calibracao de limiar **exclusivamente em `val`** (`src/modeling/train_champion.py`):
  - Melhores hiperparametros: `learning_rate = 0.03`, `n_estimators = 300`, `num_leaves = 15`, `max_depth = -1`.
  - Limiar otimo travado em `val`: **`decision_threshold = 0.55`** (`val F1 = 0.8878`, `Precision = 0.9029`, `Recall = 0.8732`).
- Avaliacao unica no conjunto `test` (`n = 545`, `MLflow run_id = f882467151494d49b16151e97006fcd5`, `artifacts/model_metadata.json`):
  - **`F1 = 0.8700`** | **`ROC-AUC = 0.9529`** | **`PR-AUC = 0.9447`** | **`Accuracy = 0.8991`** (`Precision = 0.8762`, `Recall = 0.8638`, `Specificity = 0.9217`).
  - Matriz de confusao no `test` (`213 Dropout`, `332 Graduate`): **`TP = 184`**, **`FP = 26`**, **`TN = 306`**, **`FN = 29`**.
- Top 5 features globais por `mean(|SHAP|)` (`artifacts/error_analysis.md`):
  1. `cu_1st_approved` (`1.9502` — mais aprovacoes reduzem fortemente o risco)
  2. `tuition_fees_up_to_date` (`0.4810` — mensalidades em dia reduzem o risco)
  3. `cu_1st_enrolled` (`0.2976` — carga matriculada alta frente a poucas aprovacoes eleva o risco)
  4. `cu_1st_grade` (`0.2899` — notas maiores no 1o semestre reduzem o risco)
  5. `scholarship_holder` (`0.2640` — ser bolsista reduz o risco)
- Exportacao para o Modulo de Servico: `artifacts/model.joblib` (Pipeline unico pre-processador + classificador) + `artifacts/model_metadata.json`.

#### Fala sugerida
> "Na Parte 3, construimos o Pipeline de Modelos rastreado no MLflow sob o experimento `evasao-academica-uci697`, gravando em cada run o hash SHA-256 do `train.parquet`. Para eliminar qualquer risco de *data leakage* estatistico, o `ColumnTransformer` — com `OneHotEncoder(handle_unknown='ignore')` nas categoricas e `StandardScaler` apenas em modelos lineares — roda dentro de um `Pipeline` unico do scikit-learn ajustado exclusivamente em `train`.
>
> Comparamos quatro familias de algoritmos avaliadas em `val` pela metrica primaria F1-Score, adequada ao desbalanceamento `39% vs 61%`: o `lightgbm` venceu com `F1 = 0.8652`, superando `xgboost` (`0.8605`), `random_forest` (`0.8531`) e `logistic_regression` (`0.8493`). Em seguida, fizemos tuning em grade deterministica e calibracao de limiar somente em `val`, selecionando `300` arvores, `num_leaves = 15`, `learning_rate = 0.03` e `decision_threshold = 0.55`, que elevou o F1 de validacao para `0.8878`.
>
> Com o pipeline e o limiar `0.55` travados, executamos uma unica avaliacao cega no conjunto `test` de `545` estudantes: obtivemos `F1 = 0.8700`, `ROC-AUC = 0.9529`, `PR-AUC = 0.9447` e `Accuracy = 0.8991`, acertando `184` verdadeiros positivos e `306` verdadeiros negativos, com apenas `26` falsos positivos e `29` falsos negativos. A analise SHAP confirmou plena coerencia com a EDA: `cu_1st_approved`, `tuition_fees_up_to_date`, `cu_1st_enrolled`, `cu_1st_grade` e `scholarship_holder` sao as 5 variaveis mais determinantes. Por fim, exportamos o pipeline completo em `artifacts/model.joblib` junto com `artifacts/model_metadata.json` para consumo pela API na Parte 4."

---

### 2.4 Integrante 4 (8:30 – 11:30) — Parte 4: Modulo de Servico FastAPI, Validacao, Testes e Demo ao Vivo

#### O que mostrar na tela (Passo a Passo da Demo ao Vivo)
1. Apontar o **Header fixo** do Dashboard (`http://127.0.0.1:8000/`): mostrar o badge de `GET /health` reportando `status: ok`, modelo `lightgbm v1.0.0`, `threshold: 0.55` e `mlflow_run_id`.
2. Abrir a **Aba 4 — Simulador ao Vivo (`/predict` & `/predict/batch`)**:
   - **Passo 1 (Perfil Real de Alto Risco):** clicar em **"Alto Risco — Dropout"** e executar a predicao -> mostrar retorno `Dropout`, probabilidade **`99,87%`** (`0.9987`), acima do marcador `0.55`, com badge `risk_level = alto` (aluno inadimplente, devedor, `0` aprovacoes em `4` disciplinas no 1o semestre).
   - **Passo 2 (Perfil Real de Baixo Risco):** clicar em **"Baixo Risco — Graduate"** e executar a predicao -> mostrar retorno `Graduate`, probabilidade **`7,86%`** (`0.0786`), abaixo de `0.35`, com badge `risk_level = baixo` (mensalidade em dia, `18` disciplinas aprovadas com media `11,67`).
   - **Passo 3 (Sensibilidade ao vivo alinhada ao SHAP):** no perfil de Baixo Risco, reduzir `cu_1st_approved` para `0` e desmarcar `tuition_fees_up_to_date` (`0`), clicando em calcular -> mostrar a barra cruzar imediatamente o limiar `0.55` para `Dropout`.
   - **Passo 4 (Predicao em Lote):** acionar o botao de **teste em lote (`POST /predict/batch`)** enviando os 2 perfis simultaneamente e exibir a tabela consolidada (`count = 2`, preservando a ordem da entrada).
3. Clicar no link **`/docs` (Swagger UI)**:
   - Expandir `POST /predict` para evidenciar o schema Pydantic v2 `StudentFeatures` (30 campos estritos alinhados ao `contracts/feature_schema.json`, `extra="forbid"` e restricoes de dominio).
4. Mostrar no terminal o resultado limpo da suite automatizada:
   ```powershell
   uv run pytest -v
   ```

#### Numeros e mecanismos tecnicos obrigatorios na fala
- Endpoints REST servidos:
  - `GET /health`: status operacional (`ok` ou `degraded`) e linhagem completa (`model_name`, `model_version`, `mlflow_run_id`, `dataset_version`, `decision_threshold`).
  - `POST /predict`: inferencia unitaria retornando `prediction`, `target` (`0`/`1`), `dropout_probability`, `decision_threshold` (`0.55`), `risk_level` (`baixo` `< 0.35`, `medio` `[0.35, 0.55)`, `alto` `>= 0.55`), `model_version` e `mlflow_run_id`.
  - `POST /predict/batch`: inferencia vetorizada em lote para `1` ate `500` estudantes por requisicao (`max_length = 500`).
  - `GET /`, `GET /api/overview` e `GET /api/artifacts/shap_summary.png`: camada de demonstracao autocontida (HTML/CSS/JS puro, zero dependencia de Node ou CDN externo).
- Validacao estrita Pydantic v2 (`HTTP 422 Unprocessable Entity`): rejeita campos extras nao previstos no contrato (`extra="forbid"`, ex.: tentativa de enviar coluna do 2o semestre), campos ausentes ou valores fora do dominio (`age_at_enrollment` fora de `[15, 100]`, `cu_1st_grade` fora de `[0, 20]`, `admission_grade` fora de `[0, 200]`, lote vazio ou `> 500`).
- Resiliencia e modo degradado (`HTTP 503 Service Unavailable`): se `artifacts/model.joblib` estiver ausente no boot, o processo Uvicorn nao cai — `GET /health` responde `200` com `status: "degraded"` detalhando o erro, enquanto `/predict` e `/predict/batch` respondem `503` orientando o comando `uv run python -m src.modeling.train_champion`.
- Suite de testes automatizados (`uv run pytest -v`): cobre ponta a ponta dados (`Partes 1/2`), modelagem (`Parte 3`) e servico (`Parte 4` com `FastAPI TestClient`, limites de fronteira, categorias ineditas e modo degradado).

#### Fala sugerida
> "Por fim, na Parte 4, encapsulamos o binario `artifacts/model.joblib` e seus metadados em um servico REST com FastAPI e Pydantic v2. No topo do Dashboard em `GET /`, o badge consome `GET /health` em tempo real, expondo a linhagem completa do modelo em producao: `lightgbm v1.0.0`, `decision_threshold = 0.55`, versao `1.0.0` do dataset e o `mlflow_run_id`.
>
> Aqui na Aba 4 fazemos a inferencia ao vivo contra `POST /predict`. Ao carregar o perfil real de Alto Risco — estudante inadimplente e sem aprovacoes no 1o semestre — a API retorna `Dropout` com probabilidade de `99,87%` e nivel de risco `alto`. Ja no perfil real de Baixo Risco — adimplente com `18` creditos aprovados — o modelo retorna `Graduate` com apenas `7,86%` de probabilidade de evasao. Se alterarmos ao vivo as duas principais variaveis apontadas pelo SHAP (`cu_1st_approved` e `tuition_fees_up_to_date`), vemos a probabilidade cruzar o marcador de `0.55` instantaneamente. Tambem disponibilizamos `POST /predict/batch` para pontuar turmas inteiras de ate `500` alunos em uma unica chamada vetorizada, como demonstrado aqui na tabela em lote.
>
> No Swagger UI em `/docs`, todo payload passa pelo contrato estrito `StudentFeatures` com `extra='forbid'` e limites fisicos de dominio: qualquer campo faltante, fora de faixa ou coluna indevida do 2o semestre e barrado com HTTP `422` antes de tocar no modelo. Alem disso, implementamos inicializacao resiliente via `lifespan`: na falta do binario, o servico entra em modo `degraded` no `/health` e responde `503` orientativo nas rotas de predicao, sem derrubar o servidor. Todo o sistema e validado via `uv run pytest -v` com 100% dos testes passando. Encerramos nossa apresentacao e estamos a disposicao para a arguicao."

---

## 3. Banco de Perguntas e Respostas da Arguicao Oral (12 Perguntas Provaveis)

### P1. Por que voces escolheram a base UCI 697 em vez dos microdados do Censo da Educacao Superior do INEP ou da base OULAD?
**Resposta objetiva:** Avaliamos as tres opcoes (documentado em `docs/pesquisa-evasao-escolar.md` e `docs/racional-recorte.md`). Os microdados publicos recentes do INEP sofreram anonimizacao severa pos-LGPD, removendo o acompanhamento individual longitudinal simples por aluno sem cruzamentos pesados de múltiplos gigabytes, enquanto a OULAD foca em cliques de ensino a distancia modular britanico. A **UCI 697** ofereceu granulometria individual real (`4.424` universitarios presenciais/noturnos), variaveis socioeconomicas, macroeconomicas e academicas por semestre, download publico deterministico via URL unica e aderencia direta a um servico REST de alerta precoce para coordenacoes de curso.

### P2. Voces excluiram 794 alunos com `Target = Enrolled` (17,95% da base). Isso nao desperdiça dados ou introduz vies de selecao?
**Resposta objetiva:** Sim, ha perda de `17,95%` das linhas brutas, e reconhecemos esse *trade-off* explicitamente em `docs/racional-recorte.md`. Contudo, alunos `Enrolled` configuram **censura a direita**: no instante em que a base foi extraida, eles ainda estavam cursando e seu desfecho final (`Dropout` ou `Graduate`) era desconhecido (na EDA vimos que suas medias de 1o semestre ficam exatamente em posicao intermediaria: `4,32` aprovacoes contra `6,23` em `Graduate` e `2,55` em `Dropout`). Incluir `Enrolled` como uma terceira classe transformaria o problema em prever "quem ainda nao terminou o curso", o que mistura tempo de integralizacao com evasao; e rotula-los arbitrariamente como nao-evadidos contaminaria a classe `Graduate` com futuros desistentes. Na operacao real, alunos atualmente matriculados sao justamente a **populacao-alvo de inferencia** na API ao fim do 1o semestre, nao exemplos rotulados de treino.

### P3. Quais mecanismos concretos impedem *data leakage* (vazamento de dados) ao longo do projeto?
**Resposta objetiva:** Combatemos tres tipos distintos de *leakage*:
1. **Leakage temporal de features:** removemos na Parte 2 todas as `6` colunas `Curricular units 2nd sem (...)`, pois o momento da decisao e o fim do 1o semestre (manter `2nd sem approved`, que tem correlacao `-0.6540` com `Dropout`, inflaria artificialmente as metricas mas tornaria o sistema inutil no 1o semestre).
2. **Leakage entre splits por duplicatas:** deduplicamos por `subset=NOMES` (apenas pelas 30 features) *antes* do `train_test_split`, impedindo que registros identicos caiam simultaneamente em `train` e `test`.
3. **Leakage estatistico de pre-processamento e selecao:** `preprocess.py` nao aplica nenhuma estatistica aprendida; `OneHotEncoder` e `StandardScaler` vivem dentro do `sklearn.pipeline.Pipeline` ajustado (`fit`) apenas em `X_train`; a EDA preditiva usou exclusivamente `train.parquet`; a escolha da familia, hiperparametros e `decision_threshold = 0.55` usaram apenas `val.parquet`; e `test.parquet` foi tocado uma unica vez para reportar as metricas finais.

### P4. Por que a deduplicacao em `preprocess.py` usa `subset=NOMES` em vez de considerar todas as colunas incluindo `target`? E se houver rotulo conflitante?
**Resposta objetiva:** Se dois alunos possuem exatamente os mesmos valores nas `30` features de entrada, mas um evadiu (`target = 1`) e outro formou (`target = 0`), usar `drop_duplicates()` na linha inteira manteria ambos. Caso um caisse em `train` e outro em `test`, haveria memorizacao/contaminacao do vetor de entrada entre conjuntos; caso ambos caissem em `train`, introduziriam ruido irredutivel para o mesmo ponto `x`. Usar `drop_duplicates(subset=NOMES, keep="first")` garante unicidade estrita no espaco de features antes da divisao. Na versao `1.0.0` da UCI 697 auditamos e constatamos `0` duplicatas exatas e `0` conflitantes (`3.630 -> 3.630`), mas a salvaguarda permanece ativa e coberta por testes unitarios.

### P5. Qual o papel arquitetural do arquivo `contracts/feature_schema.json`?
**Resposta objetiva:** Ele e a fonte unica de verdade (*Single Source of Truth*) que desacoplou o trabalho paralelo dos 4 integrantes. Gerado deterministicamente pela Parte 2, define a ordem exata das `30` features, o mapeamento do nome bruto da UCI para `snake_case`, o papel semantico (`numeric`, `categorical`, `binary`), o `dtype` e a codificacao do alvo (`Dropout = 1`, `Graduate = 0`). A Parte 3 le esse JSON para montar automaticamente os ramos do `ColumnTransformer` e ordenar colunas na inferencia; a Parte 4 espelha exatamente esses 30 campos e tipos no `StudentFeatures` do Pydantic e nos testes de contrato.

### P6. Por que escolheram o F1-Score como metrica primaria e calibraram o `decision_threshold` em `0.55` em vez de manter `0.50`?
**Resposta objetiva:** Apos remover `Enrolled`, a base apresenta moderado desbalanceamento (`39,1%` `Dropout` vs `60,9%` `Graduate`), de modo que a Acuracia isolada privilegiaria a classe majoritaria `Graduate`. O **F1-Score** na classe positiva `Dropout` equilibra **Recall** (nao deixar alunos em risco evadirem sem alerta) e **Precision** (nao sobrecarregar a assistencia estudantil com alarmes falsos). Como o `LGBMClassifier` foi treinado com `class_weight="balanced"`, as probabilidades brutas tendem a ser ligeiramente deslocadas para cima a favor da classe minoritaria (`Dropout`). Ao varrer limiares de `0.10` a `0.90` (passo `0.01`) exclusivamente em `val`, o limiar `0.55` compensou esse deslocamento do `class_weight="balanced"`, elevando a precisao em `val` para `90,29%` sem derrubar o recall (`87,32%`), maximizando `val F1 = 0.8878` e generalizando em `test` com `F1 = 0.8700`.

### P7. No `experiment_report.json`, a Regressao Logistica teve ROC-AUC em `val` de `0.9445`, contra `0.9394` do LightGBM. Por que o LightGBM foi eleito campeao?
**Resposta objetiva:** Porque o protocolo experimental travou previamente o **F1-Score** em `val` como criterio primario de selecao (com `ROC-AUC` e `PR-AUC` apenas como criterios de desempate). Com `class_weight="balanced"` no limiar padrao `0.50`, a Regressao Logistica produziu muitos falsos positivos (`Precision = 0.8267`), ficando em 4o lugar em F1 (`0.8493`) e Acuracia (`0.8787`), enquanto o LightGBM obteve o melhor equilibrio de fronteira (`F1 = 0.8652`, `Precision = 0.8714`, `Accuracy = 0.8952`) por capturar interacoes nao lineares (por exemplo, a razao implicita entre `cu_1st_approved` e `cu_1st_enrolled` combinada com `age_at_enrollment` e `tuition_fees_up_to_date`). Apos o tuning em `val`, o LightGBM atingiu no conjunto `test` `ROC-AUC = 0.9529` e `PR-AUC = 0.9447`, superando amplamente o baseline linear tambem em ordenacao global.

### P8. Como voces interpretam os 26 Falsos Positivos (`FP`) e os 29 Falsos Negativos (`FN`) do modelo campeao no conjunto de teste?
**Resposta objetiva:** Documentamos essa analise por quadrante em `artifacts/error_analysis.md`:
- **Falsos Positivos (`FP = 26`, `FPR = 7,83%`):** alunos que se formaram, mas que no 1o semestre tiveram desempenho genuinamente fragil (`media de 3,88` disciplinas aprovadas e nota `8,97`, contra `6,46` aprovacoes e nota `12,71` nos `TN`). Do ponto de vista pedagogico, o erro tem custo baixo: acionar tutoria preventiva para um aluno que reprovou metade das disciplinas do 1o semestre e desejavel, mesmo que ele viesse a se recuperar sozinho.
- **Falsos Negativos (`FN = 29`, `FNR = 13,62%`):** alunos que evadiram, mas no 1o semestre exibiam perfil saudavel quase identico aos formandos (`5,86` aprovacoes em `6,52` matriculadas, nota `11,54` e `96,55%` em dia com mensalidades). Trata-se de **evasao tardia** desencadeada a partir do 2o semestre por choques externos ou reprovacoes futuras — a existencia desses 29 casos comprova que nosso recorte nao "espiou" variaveis do 2o semestre.

### P9. Na base UCI, variaveis como `course` (ex.: `9773`), `application_mode` e `nationality` sao numeros inteiros. Como o modelo as trata e o que ocorre na API se chegar um codigo de curso novo, nunca visto no treino?
**Resposta objetiva:** Embora codificadas com inteiros, essas `9` colunas nao possuem relacao ordinal (o curso `9773` nao e "maior" que `9003`). Por isso, em `contracts/feature_schema.json` elas estao tipadas como `categorical` e passam pelo `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` dentro do `ColumnTransformer`. Se a API receber em producao um codigo inteiro positivo inedito (ex.: um curso recem-criado `99999`), o Pydantic aceita (`ge=0`), o `OneHotEncoder` codifica todas as dummies conhecidas daquela feature como zero sem lancar excecao, e o LightGBM realiza a inferencia normalmente apoiado nas demais 29 variaveis (comportamento verificado por teste dedicado em `tests/test_serving_api.py`).

### P10. O que acontece na API FastAPI se o arquivo `artifacts/model.joblib` nao existir ou falhar ao carregar?
**Resposta objetiva:** Projetamos o `ModelService` com modo degradado explicito no ciclo `lifespan` do FastAPI. O servidor sobe normalmente sem crash: `GET /health` retorna HTTP `200` com `"status": "degraded"`, `"model_loaded": false` e o diagnostico em `"detail"`, permitindo que ferramentas de monitoramento diferenciem processo vivo de modelo ausente; ja `POST /predict` e `POST /predict/batch` retornam HTTP `503 Service Unavailable` com mensagem clara instruindo a geracao do artefato via `uv run python -m src.modeling.train_champion`.

### P11. Como a stack `uv` + `DVC` + `MLflow` garante reprodutibilidade ponta a ponta em outra maquina?
**Resposta objetiva:** Em tres camadas complementares:
1. **Ambiente e codigo (`uv` + Git):** `.python-version` (`3.13`), `pyproject.toml` e `uv.lock` garantem via `uv sync` exatamente as mesmas versoes binarias de `scikit-learn`, `lightgbm`, `xgboost`, `shap`, `mlflow` e `fastapi`.
2. **Dados (`DVC` + Manifestos SHA-256):** `data/raw/data.csv.dvc`, `dvc.yaml`, `params.yaml` (`seed = 42`) e os manifestos `raw_v1.0.0.json` e `processed_v1.0.0.json` garantem que os Parquet de treino, validacao e teste tenham sempre os mesmos hashes SHA-256 (`1f220f83...` para `train.parquet`).
3. **Experimentos e Modelo (`MLflow` + Metadados):** todas as runs fixam `random_state = 42` e registram a tag `dataset_train_sha256`; `artifacts/model_metadata.json` grava o `mlflow_run_id` (`f882467151494d49b16151e97006fcd5`), que por sua vez e exposto em tempo real pela FastAPI em `GET /health` e em cada resposta de `POST /predict`.

### P12. Quais sao as principais limitacoes do trabalho e como adaptariamos este sistema para uso real na UFC?
**Resposta objetiva:** Destacamos tres limitacoes e o caminho de evolucao:
1. **Dominio geografico e institucional (`Dataset Shift`):** a UCI 697 reflete uma instituicao portuguesa (com cobranca de propinas/mensalidades, escala de notas `0–20` e codigos de ingresso locais). Em uma universidade federal publica e gratuita como a UFC, variaveis como `tuition_fees_up_to_date` e `debtor` nao existem e seriam substituidas por indicadores de assistencia estudantil (bolsas PRAE, auxilio-moradia, restaurante universitario, deslocamento) e notas na escala `0–10` via SIGAA.
2. **Janela fixa no 1o semestre:** o modelo atual avalia apenas a fotografia ao fim do 1o semestre (nao captura evasao tardia do 2o/3o ano, origem dos nossos `29` falsos negativos); a evolucao natural seria treinar modelos por marco semestral (pos-1o, pos-2o, pos-3o semestre).
3. **Monitoramento pos-deploy:** adicionar deteccao de *data drift* nas distribuicoes de entrada da API a cada novo ingresso anual do SiSU.

---

## 4. Checklist Pre-Apresentacao (15 Minutos Antes) e Plano B de Contingencia

### 4.1 Checklist Rapido (T-15 min antes de entrar na banca)

1. **Confirmar diretorio e ambiente virtual sincronizado:**
   ```powershell
   cd tb-final-esi
   uv sync
   ```
2. **Conferir presenca dos artefatos criticos em disco:**
   - `data/raw/data.csv` e `data/manifests/raw_v1.0.0.json`
   - `data/processed/train.parquet`, `val.parquet`, `test.parquet` e `data/manifests/processed_v1.0.0.json`
   - `contracts/feature_schema.json`
   - `artifacts/experiment_report.json`, `artifacts/model.joblib`, `artifacts/model_metadata.json`, `artifacts/error_analysis.md` e `artifacts/shap_summary.png`
3. **Executar suite de testes para deixar terminal pronto para exibicao:**
   ```powershell
   uv run pytest -v
   ```
4. **Subir a API FastAPI no Terminal 1:**
   ```powershell
   uv run uvicorn src.serving_api.app:app --reload
   ```
5. **(Opcional) Subir o MLflow UI no Terminal 2:**
   ```powershell
   uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
   ```
6. **Abrir e validar as abas do navegador (zoom em 110%–125% para projecao em sala):**
   - Aba navegador 1: `http://127.0.0.1:8000/` -> clicar nas **4 abas** do Dashboard para confirmar KPIs (`GET /api/overview`), imagem SHAP (`GET /api/artifacts/shap_summary.png`) e um clique de teste em `POST /predict`.
   - Aba navegador 2: `http://127.0.0.1:8000/docs` (Swagger UI).
   - Aba navegador 3 (opcional): `http://127.0.0.1:5000` (MLflow UI).
   - Editor / IDE aberto com fonte legivel nos arquivos-chave: `docs/racional-recorte.md`, `contracts/feature_schema.json`, `src/data_preparation/preprocess.py`, `src/modeling/train_champion.py` e `src/serving_api/app.py`.

---

### 4.2 Plano B de Contingencia

#### Cenario A — Sem internet na sala da apresentacao
- **Impacto:** Zero na demonstracao. O Dashboard Web Multi-Abas (`src/serving_api/static/index.html`) foi construido sem nenhum CDN externo, fonte remota ou biblioteca JavaScript online; todos os dados, splits, binario `model.joblib` e imagem `shap_summary.png` ja estao locais.
- **Cuidado unico:** **Nao** apagar `data/raw/data.csv` nem rodar `scripts/extract.py` sem internet (pois `extract.py` baixa da UCI caso o arquivo nao exista; se `data/raw/data.csv` ja estiver presente, todo o resto do pipeline roda 100% offline, e `uv run --offline ...` evita consultas de rede do `uv`).

#### Cenario B — Porta `8000` ja ocupada na maquina de apresentacao
- Subir o Uvicorn imediatamente na porta alternativa `8001`:
  ```powershell
  uv run uvicorn src.serving_api.app:app --port 8001
  ```
- Acessar `http://127.0.0.1:8001/` e `http://127.0.0.1:8001/docs` (todas as chamadas `fetch` do Dashboard usam caminhos relativos `/health`, `/api/overview`, `/predict` e `/predict/batch`, funcionando em qualquer porta sem editar codigo).

#### Cenario C — MLflow UI (`:5000`) indisponivel ou `mlflow.db` nao gerado na maquina local
- **Solucao imediata (sem atrasar a banca):** usar diretamente a **Aba 3 do Dashboard** (`http://127.0.0.1:8000/`), que ja renderiza o ranking oficial de `artifacts/experiment_report.json`, os metadados e o `mlflow_run_id` de `artifacts/model_metadata.json`, a matriz de confusao de `artifacts/error_analysis.md` e o grafico `artifacts/shap_summary.png`.
- **Se o professor pedir para regenerar o banco `mlflow.db` ao vivo (< 20 segundos):**
  ```powershell
  uv run python -m src.modeling.experiments
  uv run python -m src.modeling.train_champion
  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
  ```

#### Cenario D — Badge do Dashboard aparecer em `degraded` (`model.joblib` ou `shap_summary.png` ausente em clone limpo)
- Regenerar os artefatos da Parte 3 em menos de 30 segundos e reiniciar o Uvicorn:
  ```powershell
  uv run python -m src.modeling.experiments
  uv run python -m src.modeling.train_champion
  uv run python -m src.modeling.interpretability
  ```
