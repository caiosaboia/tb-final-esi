# Divisao do Trabalho em 4 Partes (4 Integrantes)

Como a avaliacao inclui **arguicao oral individual** (ate 10/12/2026) e a equipe conta com **4 integrantes**, a divisao abaixo consolida o **Modulo de Pipeline de Modelos** em uma unica entrega, garantindo que cada integrante seja dono de uma vertente clara e verificavel dentro dos tres modulos obrigatorios.

## Visao Geral das 4 Partes

| Parte | Modulo Correspondente | Foco Principal | Entregaveis Esperados |
|-------|-----------------------|----------------|-----------------------|
| **Parte 1** | Pipeline de Dados (A) | Extracao, Recorte e Ingestao | Script de extracao/download, camada de dados brutos (`raw`) e documento de racional de recorte |
| **Parte 2** | Pipeline de Dados (B) | Limpeza, Splits, Contrato e EDA | Pipeline de tratamento, notebook de EDA, splits Parquet, `feature_schema.json`, manifesto `processed` e `dvc.yaml` |
| **Parte 3** | Pipeline de Modelos (Completo) | Experimentacao, Campeao e Serializacao | Baseline, experimentos no MLflow, tuning/threshold do campeao, analise de erros/SHAP, `train_champion.py` e binario `model.joblib` |
| **Parte 4** | Modulo de Servico | API, Testes e Demonstracao | API REST FastAPI encapsulando o binario, validacao Pydantic, testes automatizados e roteiro/interface de demo |

---

## Detalhamento por Integrante

### Integrante 1 — Extracao, Recorte e Versionamento de Dados Brutos (Pipeline de Dados A)
- Automatizar a coleta da base publica **UCI 697** (*Predict Students' Dropout and Academic Success*, `scripts/extract.py`) sem alteracao do arquivo bruto.
- Estabelecer e documentar formalmente o **racional de recorte e selecao dos dados** em `docs/racional-recorte.md` (classificacao binaria `Dropout` vs `Graduate`, exclusao de `Enrolled` e remocao das 6 colunas do 2º semestre para evitar *data leakage*).
- Garantir reprodutibilidade e **versionamento da camada `raw`** (`data/raw/data.csv.dvc` + manifesto `data/manifests/raw_v1.0.0.json` no Git com origem, filtros, contagens e hash SHA-256).

### Integrante 2 — Limpeza, Engenharia de Features, EDA e Versionamento de Dados Tratados (Pipeline de Dados B)
- Conduzir a Analise Exploratoria de Dados (EDA): distribuicoes, correlacoes, desbalanceamento de classes (`Dropout` vs `Graduate`), valores ausentes e outliers.
- Implementar o pipeline de limpeza, aplicacao do recorte definido na Parte 1 (30 atributos ate o 1º semestre) e engenharia de features.
- Definir a estrategia de particionamento estratificado (treino, validacao e teste) prevenindo *data leakage* e **versionar a camada `processed`** (snapshots `vX.Y.Z`, linhagem ligada ao `raw_v1.0.0.json` e `contracts/feature_schema.json`).

### Integrante 3 — Pipeline de Modelos Completo: Experimentacao, Campeao, MLflow e Binario
- Definir as metricas de avaliacao adequadas ao problema (ex.: F1, ROC-AUC, PR-AUC, Recall) e construir um modelo *baseline* simples para referencia.
- Executar experimentos sistematicos no **MLflow Tracking** comparando pelo menos 3 a 4 familias de modelos candidatos (ex.: Regressao Logistica, Random Forest, XGBoost/LightGBM), registrando parametros, metricas e a versao do dataset (`processed_v1.0.0.json`).
- Selecionar o modelo campeao, otimizar hiperparametros e limiar (*threshold*), realizar analise de erros e interpretabilidade (importancia de variaveis / SHAP) para fundamentar a defesa oral.
- Registrar o modelo no **MLflow** e empacotar o pipeline completo (pre-processamento + modelo treinado) em um **binario serializado** (`artifacts/model.joblib`) com `artifacts/experiment_report.json` e `artifacts/model_metadata.json` (`mlflow_run_id`, versao do dataset e contrato de entrada/saida).

### Integrante 4 — Modulo de Servico com FastAPI e Demonstracao
- Desenvolver o servico web em **FastAPI** que carrega o binario do modelo campeao e expoe endpoints de predicao e verificacao de saude (`/health`, `/predict`).
- Implementar validacao de dados de entrada (Pydantic alinhado a `contracts/feature_schema.json`), tratamento de erros e testes automatizados dos endpoints (`pytest` + `TestClient`).
- Preparar a **demonstracao pratica** para o dia 10/12 (Swagger UI `/docs`, colecao de requisicoes ou pequena interface cliente) e documentar como executar o projeto de ponta a ponta.

---

## Pontos de Integracao e Preparacao para a Arguicao

Para evitar problemas na integracao e garantir bom desempenho de todos na arguicao individual:

1. **Contrato de dados (Partes 1 -> 2 -> 3):** fechado em `contracts/feature_schema.json` e `data/processed/{train,val,test}.parquet`.
2. **Contrato de inferencia (Partes 3 -> 4):** definir exatamente quais campos o binario espera receber (`feature_schema.json`) e o formato JSON da resposta da API.
3. **Revisao cruzada antes de 08/12:** todos os 4 integrantes devem rodar o projeto completo localmente e revisar o racional de recorte, a escolha do modelo campeao e o fluxo da API.
