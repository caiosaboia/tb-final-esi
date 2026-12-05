# Divisao do Trabalho em 5 Partes (5 Integrantes)

Como a avaliacao inclui **arguicao oral individual** (ate 10/12/2026), a divisao abaixo garante que cada integrante seja dono de uma entrega clara e verificavel dentro dos tres modulos obrigatorios, mantendo integracao continua entre as etapas.

## Visao Geral das 5 Partes

| Parte | Modulo Correspondente | Foco Principal | Entregaveis Esperados |
|-------|-----------------------|----------------|-----------------------|
| **Parte 1** | Pipeline de Dados (A) | Extracao, Recorte e Ingestao | Script de extracao/download, camada de dados brutos e documento de racional de recorte |
| **Parte 2** | Pipeline de Dados (B) | Limpeza, Feature Engineering e EDA | Pipeline de tratamento, notebook/relatorio de EDA e dataset processado (splits treino/teste) |
| **Parte 3** | Pipeline de Modelos (A) | Experimentacao e Comparacao | Baseline, experimentos com modelos candidatos, tabela comparativa de metricas |
| **Parte 4** | Pipeline de Modelos (B) | Modelo Campeao e Serializacao | Otimizacao de hiperparametros, analise de erros, script de treino reprodutivel e binario do modelo |
| **Parte 5** | Modulo de Servico | API, Testes e Demonstracao | API REST encapsulando o binario, validacao de schema, testes e roteiro/interface de demo |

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

### Integrante 3 — Experimentacao com Modelos Candidatos via MLflow (Pipeline de Modelos A)
- Definir as metricas de avaliacao adequadas ao problema (ex.: F1, ROC-AUC, PR-AUC, Recall ou RMSE/MAE) e justifica-las para a arguicao.
- Construir um modelo *baseline* simples para referencia.
- Executar experimentos sistematicos no **MLflow Tracking** comparando pelo menos 3 a 4 familias de modelos candidatos (ex.: Regressao Logistica/Ridge, Random Forest, XGBoost/LightGBM), registrando parametros, metricas e a versao DVC do dataset.

### Integrante 4 — Treino do Modelo Campeao, MLflow Registry e Binario (Pipeline de Modelos B)
- Selecionar o modelo campeao a partir das runs no **MLflow** da Parte 3 e realizar otimizacao de hiperparametros e ajuste de limiar (*threshold*), quando aplicavel.
- Realizar analise de erros e interpretabilidade (importancia de variaveis / SHAP) para fundamentar a defesa oral.
- Registrar o modelo no **MLflow** e empacotar o pipeline completo (pre-processamento + modelo treinado) em um **binario serializado** (`artifacts/model.joblib`) com `model_metadata.json` (`mlflow_run_id`, versao DVC e contrato de entrada/saida).

### Integrante 5 — Modulo de Servico com FastAPI e Demonstracao
- Desenvolver o servico web em **FastAPI** que carrega o binario do modelo campeao e expoe endpoints de predicao e verificacao de saude (`/health`, `/predict`).
- Implementar validacao de dados de entrada (Pydantic), tratamento de erros e testes automatizados dos endpoints (`pytest` + `TestClient`).
- Preparar a **demonstracao pratica** para o dia 10/12 (Swagger UI `/docs`, colecao de requisicoes ou pequena interface cliente) e documentar como executar o projeto de ponta a ponta.

---

## Pontos de Integracao e Preparacao para a Arguicao

Para evitar problemas na integracao e garantir bom desempenho de todos na arguicao individual:

1. **Contrato de dados (Partes 1 -> 2 -> 3):** acordar cedo o schema das colunas e o formato dos arquivos intermediarios (ex.: Parquet ou CSV).
2. **Contrato de inferencia (Partes 4 -> 5):** definir exatamente quais campos o binario espera receber e o formato JSON da resposta da API.
3. **Revisao cruzada antes de 08/12:** todos os 5 integrantes devem rodar o projeto completo localmente e revisar o racional de recorte, a escolha do modelo campeao e o fluxo da API.
