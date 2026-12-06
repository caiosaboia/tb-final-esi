# Trabalho Final — Engenharia de Sistemas Inteligentes (CK0444)

Repositorio inicial de escopo e planejamento do Trabalho Final da disciplina **Engenharia de Sistemas Inteligentes (CK0444)** — Universidade Federal do Ceara (UFC), semestre **2026-2**, Prof. Lincoln S. Rocha.

## Datas e Entregas

- **Envio do codigo-fonte via SIGAA:** ate 08/12/2026 (responsabilidade do lider do grupo).
- **Apresentacao, demonstracao e arguicao oral:** ate 10/12/2026 (avaliacao individual de todos os integrantes; nota ate 10 pontos).

## Arquitetura Obrigatoria (3 Modulos)

Conforme a especificacao da disciplina, o sistema final sera composto por tres modulos integrados:

1. **Modulo de Pipeline de Dados:** extracao, limpeza, tratamento, carga e recorte justificado dos dados para analise exploratoria e modelagem (com racional documentado para a arguicao).
2. **Modulo de Pipeline de Modelos:** experimentacao com modelos candidatos, selecao e treino do modelo campeao, e geracao do binario serializado.
3. **Modulo de Servico:** API que encapsula o binario do modelo treinado para inferencia, acompanhada de demonstracao funcional.

## Escopo, Base Oficial e Documentacao

- **Problema definido:** Predicao de Evasao Academica no Ensino Superior (classificacao binaria `Dropout` vs `Graduate` apos o 1º semestre) com a base **UCI 697** (*Predict Students' Dropout and Academic Success*, 4.424 alunos, 36 atributos + `Target`).
- **Stack oficial travada:** **DVC** (versionamento de dados), **MLflow** (experimentos e registro de modelos) e **FastAPI** (modulo de servico/API).

### Como obter os dados brutos (Parte 1)

```bash
python scripts/extract.py
python scripts/manifest.py
```

O CSV bruto nao e versionado diretamente no Git; a rastreabilidade da camada `raw` esta em [data/raw/data.csv.dvc](data/raw/data.csv.dvc) e [data/manifests/raw_v1.0.0.json](data/manifests/raw_v1.0.0.json).

### Documentacao

- [Racional de Recorte dos Dados (UCI 697)](docs/racional-recorte.md) — justificativa da base UCI 697, exclusao de `Enrolled` e remocao das 6 colunas do 2º semestre para evitar *data leakage*.
- [System Design (4 Vertentes + Versionamento)](docs/system-design.md) — arquitetura ponta a ponta para a base UCI 697, versionamento de dados em `raw` e `processed`, contratos e fluxo paralelo para 4 integrantes.
- [Divisao do Trabalho em 4 Partes](docs/divisao-equipe.md) — distribuicao equilibrada para os 4 integrantes, cobrindo os 3 modulos e a preparacao para a arguicao oral.
- [Pesquisa de Bases Publicas — Evasao Escolar](docs/pesquisa-evasao-escolar.md) — comparativo entre UCI, OULAD e INEP.
- [Fontes de Dados Oficiais — INEP (historico)](docs/fontes-dados-inep.md) — levantamento anterior mantido como referencia historica.
- [Propostas de Problemas de Machine Learning](docs/propostas-problemas.md) — historico das 5 opcoes avaliadas.

## Proximos Passos

1. **Parte 1 (concluida):** extracao da base UCI 697 (`scripts/extract.py`), manifesto `raw_v1.0.0.json`, `.dvc` e `docs/racional-recorte.md`.
2. **Parte 2 (concluida — PR #3):** EDA, limpeza/recorte (`Dropout` vs `Graduate`, 30 features sem 2º semestre), splits Parquet, `contracts/feature_schema.json`, manifesto `processed_v1.0.0.json` e `dvc.yaml`.
3. **Parte 3 (Pipeline de Modelos — MLflow + Binario):** experimentacao comparativa no MLflow, selecao e otimizacao do modelo campeao, analise de erros/SHAP e exportacao do binario (`artifacts/model.joblib` + `artifacts/model_metadata.json`).
4. **Parte 4 (Modulo de Servico — FastAPI):** API REST em FastAPI (`/health`, `/predict`, `/docs`), validacao Pydantic, testes automatizados e demonstracao ate 10/12/2026.
