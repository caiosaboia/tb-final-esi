# Pesquisa de Bases Publicas — Predicao de Evasao Escolar e Academica

Levantamento de bases de dados externas, publicas e abertas para estruturar um projeto de Machine Learning sobre **evasao escolar / academica** no contexto da disciplina **CK0444** (entrega do codigo ate 08/12/2026 e arguicao oral ate 10/12/2026).

---

## 1. Principais Bases Publicas Encontradas

### Opcao A — UCI: *Predict Students' Dropout and Academic Success* (Recomendada para entrega rapida)
- **Origem:** UCI Machine Learning Repository (ID 697 — dados reais de instituicao de ensino superior de Portugal, projeto SATDAP).
- **Acesso direto:**
  - Pagina: `https://archive.ics.uci.edu/dataset/697/predict+students+dropout+and+academic+success`
  - CSV direto: `https://archive.ics.uci.edu/static/public/697/data.csv`
- **Volume e estrutura:** 4.424 estudantes e 36 atributos (demograficos, socioeconomicos, macroeconomicos e desempenho academico no 1o e 2o semestres).
- **Variavel alvo (`Target`):** 3 classes (`Dropout`, `Enrolled`, `Graduate`), podendo ser tratada como classificacao multiclasse ou binaria (`Dropout` vs. permanencia/conclusao, removendo ou reclassificando `Enrolled` com recorte justificado).
- **Racional de recorte para arguicao:** Excluir `Enrolled` (alunos com desfecho ainda indefinido) para formulacao binaria limpa, e opcionalmente restringir as features ao momento de entrada + 1o semestre para simular **alerta precoce** (early warning).
- **Adequacao ao prazo (08/12):** Excelente. Download instantaneo por URL unica, sem necessidade de credenciais ou ETL pesado, e API muito intuitiva (recebe perfil do aluno e retorna probabilidade de evasao).

### Opcao B — OULAD: *Open University Learning Analytics Dataset* (Recomendada para Pipeline de Dados robusto)
- **Origem:** The Open University (Reino Unido) — benchmark classico de *Educational Data Mining*.
- **Acesso:** Disponivel publicamente no portal da Open University (`analyse.kmi.open.ac.uk/open_dataset`) e espelhos no Kaggle.
- **Volume e estrutura:** 7 tabelas relacionais (`studentInfo`, `studentAssessment`, `studentVle`, `vle`, `courses`, `assessments`, `studentRegistration`), cobrindo cerca de 32 mil matriculas e milhoes de registros de interacao no ambiente virtual (cliques).
- **Variavel alvo (`final_result`):** `Withdrawn`, `Fail`, `Pass`, `Distinction` (binarizavel como `Withdrawn` = 1 vs. demais = 0).
- **Racional de recorte para arguicao:** Definicao de janela de observacao precoce (ex.: usar apenas cliques e notas dos **primeiros 30 ou 60 dias** do curso e excluir alunos que ja haviam se desligado antes do corte) — elimina *data leakage* e gera um racional muito forte para a defesa oral.
- **Adequacao ao prazo (08/12):** Boa, com esforco medio na Vertente 1 e 2 pelos joins e agregacoes temporais.

### Opcao C — INEP: Censo Escolar + Indicadores de Rendimento (Dados Reais do Brasil / Ceara)
- **Origem:** Instituto Nacional de Estudos e Pesquisas Educacionais Anisio Teixeira (INEP) — Governo Federal.
- **Acesso:**
  - Portal oficial: `https://www.gov.br/inep/pt-br/acesso-a-informacao/dados-abertos/microdados/censo-escolar`
  - Via **Base dos Dados** (SQL / Python `basedosdados` sobre BigQuery, ate 1 TB/mes gratuito): tabelas `basedosdados.br_inep_ideb`, `basedosdados.br_inep_indicadores_educacionais` e `basedosdados.br_inep_censo_escolar`.
- **Ressalva importante (LGPD):** Nos anos recentes, os microdados abertos do Censo Escolar nao trazem mais identificador longitudinal individual do aluno por adequacao a LGPD. Portanto, a modelagem com dados abertos do INEP e feita em **nivel de escola ou municipio** (nao por aluno individual).
- **Variavel alvo:** `taxa_abandono` (regressao da taxa de abandono escolar ou classificacao de escolas com alto risco de abandono acima de um limiar, ex.: > 5%).
- **Features:** Infraestrutura escolar (biblioteca, internet, laboratorio, acessibilidade), localizacao (urbana/rural), dependencia administrativa (municipal/estadual/federal/privada), distorcao idade-serie, media de alunos por turma e historico de rendimento.
- **Racional de recorte para arguicao:** Recorte geografico e temporal (ex.: escolas publicas de Ensino Medio do **Ceara** ou **Nordeste** entre 2019 e 2023, treinando em anos anteriores e testando no ano mais recente). Excelente apelo regional na UFC.

### Opcao D — INEP: Censo da Educacao Superior (Brasil)
- **Origem:** INEP (Microdados do Censo da Educacao Superior / InepData / Base dos Dados).
- **Volume e estrutura:** Dados anuais de instituicoes (IES), cursos e matriculas no ensino superior brasileiro (modalidade presencial vs. EaD, categoria publica vs. privada, situacao de vinculo e taxas de desistencia/permanencia por curso).
- **Uso em ML:** Predicao da taxa de desistencia por curso/IES ou classificacao de cursos com risco elevado de evasao.

---

## 2. Comparativo Pratico para Decisao do Grupo

| Base | Granularidade | Esforco de ETL | Risco de Prazo (08/12) | Ponto Forte na Arguicao |
|------|---------------|----------------|------------------------|-------------------------|
| **UCI Dropout (ID 697)** | Aluno individual | Baixo | Muito baixo | Rapidez, 36 features ricas e demo clara de risco por aluno |
| **OULAD** | Aluno + cliques temporais | Medio-Alto | Medio | Pipeline relacional + recorte temporal anti-leakage |
| **INEP Censo Escolar (BD)** | Escola / Municipio (Brasil) | Medio | Baixo-Medio | Dados reais do Brasil/Ceara e impacto social |
| **INEP Educacao Superior** | Curso / IES (Brasil) | Medio-Alto | Medio | Contexto universitario brasileiro |

---

## 3. Recomendacao

- **Caminho mais seguro e completo para 08/12:** **UCI Student Dropout (ID 697)** se o grupo quiser prever **risco individual de evasao por aluno**, ou **INEP Censo Escolar via Base dos Dados (recorte Ceara/Nordeste)** se o grupo preferir **dados reais brasileiros em nivel de escola**.
- **Caminho de maior riqueza em engenharia de dados:** **OULAD**, caso a Vertente 1 e a Vertente 2 queiram demonstrar integracao de multiplas tabelas e janelas temporais de engajamento.
