# Fontes de Dados Oficiais — INEP (Evasao / Abandono Escolar)

Este documento centraliza os links oficiais e os caminhos de acesso a base de dados do **INEP** definida pelo grupo para o projeto de predicao de evasao/abandono escolar. Nenhuma extracao ou implementacao de codigo foi realizada ainda — este e o mapa de referencia para a Vertente 1.

---

## 1. Links Oficiais das Bases do INEP

1. **Portal Oficial — Microdados do Censo Escolar (INEP):**
   - Link: https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar
   - Conteudo: microdados anuais de escolas, infraestrutura, matriculas, turmas e docentes.

2. **Portal Oficial — Indicadores Educacionais e Taxas de Rendimento (INEP):**
   - Link: https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/indicadores-educacionais
   - Conteudo: taxas oficiais de **aprovacao, reprovacao e abandono** por escola, municipio, UF e etapa de ensino (variavel alvo do projeto).

3. **Portal Oficial — Microdados do Censo da Educacao Superior (alternativa / complementar):**
   - Link: https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-da-educacao-superior
   - Conteudo: dados de cursos, IES e indicadores de trajetoria/desistencia no ensino superior.

4. **Acesso Estruturado via Base dos Dados (BigQuery / Python `basedosdados`):**
   - Portal: https://basedosdados.org/
   - Conjuntos relevantes ja tratados e particionados:
     - `basedosdados.br_inep_censo_escolar` (escolas, turmas, matriculas)
     - `basedosdados.br_inep_ideb` (notas e taxas de rendimento/abandono)
     - `basedosdados.br_inep_indicadores_educacionais` (indicadores contextuais por escola/rede)
   - Observacao: uso gratuito dentro da cota mensal do Google BigQuery (1 TB/mes), ideal para aplicar filtros de recorte (`ano`, `sigla_uf`) antes de baixar localmente.

---

## 2. Definicao de Granularidade e Recorte (Atencao a LGPD)

- Por adequacao a **LGPD**, os microdados abertos recentes do Censo Escolar nao disponibilizam identificador longitudinal individual de aluno.
- Portanto, a unidade de modelagem com dados abertos do INEP e a **escola** (ou **municipio/etapa**), prevendo:
  - **Regressao:** `taxa_abandono` da escola no ano seguinte; ou
  - **Classificacao binaria:** escola em **alto risco de abandono** (ex.: `taxa_abandono >= limiar_definido`, como 5% ou percentil 75 do recorte).
- **Sugestao de recorte inicial (a confirmar pelo grupo):**
  - **Recorte geografico:** Estado do **Ceara (CE)** ou regiao **Nordeste** (escolas publicas de Ensino Medio e/ou Ensino Fundamental anos finais).
  - **Recorte temporal:** Anos `T-3` a `T-1` para treino/validacao e ano mais recente `T` para teste (divisao cronologica estrita, sem vazamento temporal).

---

## 3. Politica de Versionamento de Dados (Vertentes 1 e 2)

Os arquivos pesados de dados **nao** devem ser versionados diretamente no Git (ja bloqueados no `.gitignore`). O versionamento sera controlado em duas camadas:

1. **Camada `raw` (Vertente 1 — Extracao):**
   - Toda extracao gera uma versao imutavel (ex.: `data/raw/v1.0.0/`).
   - Acompanha manifesto versionado no Git (`data/manifests/raw_v1.0.0.json`) contendo: URL/query exata de origem, data de coleta, filtros de recorte aplicados, quantidade de linhas/colunas e checksum SHA-256 dos arquivos.
   - Integracao planejada com ferramenta de versionamento de dados (ex.: **DVC** — a confirmar com a stack da disciplina).

2. **Camada `processed` (Vertente 2 — Preparacao):**
   - Toda execucao do pipeline de limpeza, joins e feature engineering gera uma versao imutavel (ex.: `data/processed/v1.0.0/`).
   - Acompanha manifesto de linhagem no Git (`data/manifests/processed_v1.0.0.json`) apontando qual versao `raw` originou aquele dataset, regras de tratamento aplicadas, hashes de `train/val/test` e versao do `feature_schema.json`.
