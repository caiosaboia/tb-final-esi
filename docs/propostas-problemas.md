# Propostas de Problemas de Machine Learning

Abaixo estao cinco opcoes de problemas de aprendizado de maquina adequados a especificacao da disciplina **CK0444**, considerando o prazo de entrega do codigo (08/12/2026), a necessidade de justificar o recorte de dados na arguicao oral e a facilidade de demonstracao via API.

---

## 1. Predicao de Mudanca de Software (PMS) — *Alinhada ao exemplo do enunciado*

- **Objetivo:** Prever se um determinado arquivo de codigo-fonte sera alterado ou nao na proxima janela temporal ou release de um projeto.
- **Fonte de dados:** Repositorios Git open-source reais minerados com a biblioteca **PyDriller**.
- **Racional de recorte de dados:** Selecao de 1 a 3 repositorios consolidados (ex.: projetos Python ou Java ativos), filtrando apenas arquivos de codigo-fonte (ignorando testes, docs e configuracoes) em duas janelas temporais consecutivas: janela $T_1$ para extracao de features e janela $T_2$ para rotulagem (evitando vazamento temporal).
- **Features e alvo:** Quantidade de commits, linhas adicionadas/removidas (churn), numero de autores distintos, complexidade ciclomatica acumulada e tamanho do arquivo em $T_1$; alvo binario `alterado_em_T2` (0 ou 1).
- **Modelos candidatos:** Logistic Regression, Random Forest, Gradient Boosting / XGBoost / LightGBM, MLP.
- **Demonstracao na API:** Endpoint recebe metricas de um arquivo (ou nome do arquivo de um snapshot) e retorna a probabilidade de mudanca e o risco classificado (baixo/medio/alto).
- **Vantagens:** Segue exatamente a linha do projeto de Predicao de Defeitos de Software (PDS) da disciplina e o exemplo citado pelo professor.

---

## 2. Predicao de Evasao Escolar / Academica (Dados Publicos Abertos)

- **Objetivo:** Prever o risco de evasao de um estudante (nivel individual) ou classificar escolas com alta taxa de abandono (nivel institucional), permitindo acoes preventivas.
- **Fonte de dados:** Bases publicas verificadas em [pesquisa-evasao-escolar.md](pesquisa-evasao-escolar.md), com destaque para:
  - **UCI Predict Students' Dropout and Academic Success** (4.424 alunos, 36 features, download direto em CSV);
  - **OULAD** (7 tabelas relacionais com engajamento temporal no ambiente virtual);
  - **INEP Censo Escolar / Base dos Dados** (dados oficiais brasileiros de infraestrutura e `taxa_abandono` por escola/municipio, ex.: recorte Ceara/Nordeste).
- **Racional de recorte de dados:** Na UCI, exclusao de alunos ainda `Enrolled` (desfecho aberto) e recorte de features ate o 1o semestre para alerta precoce; na OULAD, corte temporal nos primeiros 30-60 dias; no INEP, recorte por etapa de ensino (ex.: Ensino Medio publico), estado (CE/NE) e divisao cronologica por ano.
- **Features e alvo:** Dados socioeconomicos, historico academico e engajamento (nivel aluno) ou infraestrutura, distorcao idade-serie e rendimento historico (nivel escola); alvo binario de evasao/alto abandono ou regressao da taxa.
- **Modelos candidatos:** Logistic Regression, Random Forest, XGBoost, LightGBM, CatBoost.
- **Demonstracao na API:** Endpoint recebe o perfil de um estudante (ou indicadores de uma escola) e retorna a probabilidade de evasao/abandono e faixa de risco.
- **Vantagens:** Alto impacto social, bases publicas abertas e documentadas, e facil interpretabilidade na arguicao oral.

---

## 3. Predicao de Aprovacao ou Atraso de Pull Requests (Engenharia de Software)

- **Objetivo:** Prever se um Pull Request (PR) aberto em um repositorio GitHub sera aceito (`merged`) ou fechado sem merge, ou se ultrapassara um SLA de tempo de revisao.
- **Fonte de dados:** API publica do GitHub (REST/GraphQL) ou datasets publicos de PRs (GH Archive / GHTorrent).
- **Racional de recorte de dados:** Recorte por repositorios com alto volume de contribuicoes externas, excluindo PRs abertos por bots (ex.: Dependabot) e PRs ainda em aberto, com divisao temporal entre treino e teste.
- **Features e alvo:** Numero de arquivos alterados, linhas adicionadas/removidas, historico de aceitacao do autor, presenca de testes alterados, tamanho da descricao, dia/hora de abertura; alvo binario (`merged` ou `atraso_revisao`).
- **Modelos candidatos:** Logistic Regression, Random Forest, LightGBM, CatBoost.
- **Demonstracao na API:** Endpoint recebe os metadados de um PR (ou busca diretamente pela URL de um PR real no GitHub) e estima a chance de merge ou necessidade de revisao prioritaria.
- **Vantagens:** Mantem o dominio de Engenharia de Software da disciplina com demonstracao muito visual em repositorios reais.

---

## 4. Previsao de Atraso de Entregas em E-commerce (Olist Brazilian E-Commerce)

- **Objetivo:** Prever, no momento da compra ou aprovacao do pagamento, se um pedido de e-commerce sera entregue apos a data estimada.
- **Fonte de dados:** Dataset publico **Olist Brazilian E-Commerce** (Kaggle), composto por multiplas tabelas relacionais (pedidos, itens, clientes, vendedores, produtos e geolocalizacao).
- **Racional de recorte de dados:** Filtragem de pedidos efetivamente entregues (`delivered`), remocao de registros sem data de entrega ou com datas inconsistentes, exclusao de categorias com volume desprezivel e divisao cronologica (ex.: pedidos ate mes X para treino, meses seguintes para teste).
- **Features e alvo:** Distancia estimada entre CEP do vendedor e do cliente, peso/dimensoes do produto, preco e valor do frete, prazo prometido, historico de atraso do vendedor, sazonalidade; alvo binario `entregue_com_atraso`.
- **Modelos candidatos:** Logistic Regression, Random Forest, XGBoost, LightGBM.
- **Demonstracao na API:** Endpoint simula o checkout de um pedido (origem, destino, peso, valor, prazo) e retorna a probabilidade de atraso para acoes preventivas de logistica.
- **Vantagens:** Pipeline de dados rico (multiplos joins, limpeza real, engenharia de features geograficas e temporais) e facil de explicar na arguicao.

---

## 5. Deteccao de Fraude em Transacoes Financeiras (ou Risco de Credito)

- **Objetivo:** Classificar transacoes financeiras como legitimas ou fraudulentas (ou classificar solicitacoes de credito quanto ao risco de inadimplencia).
- **Fonte de dados:** Credit Card Fraud Detection, IEEE-CIS Fraud Detection ou Home Credit / German Credit (Kaggle).
- **Racional de recorte de dados:** Definicao de amostragem controlada para viabilidade computacional (se dataset muito grande), separacao temporal estrita para evitar leakage, e justificativa tecnica de metricas para dados altamente desbalanceados (Precision-Recall AUC, F1, Recall em vez de apenas acuracia).
- **Features e alvo:** Valor da transacao, horario, frequencia recente, perfil do estabelecimento/cliente (ou componentes anonimizadas); alvo binario `fraude` / `inadimplente`.
- **Modelos candidatos:** Logistic Regression com `class_weight`, Random Forest, LightGBM, XGBoost (comparando estrategias de balanceamento e ajuste de threshold).
- **Demonstracao na API:** Endpoint de scoring em tempo real que recebe uma transacao e devolve a decisao (`aprovar`, `revisar`, `bloquear`) com base no score e limiar calibrado.
- **Vantagens:** Gera otima discussao tecnica na arguicao sobre desbalanceamento, custo de falso positivo vs. falso negativo e calibracao de threshold.

---

## Tabela Comparativa Rapida

| # | Problema | Complexidade do Pipeline de Dados | Esforco para Prazo (08/12) | Destaque na Arguicao |
|---|----------|-----------------------------------|----------------------------|----------------------|
| 1 | Predicao de Mudanca de Software (PMS) | Alta (mineracao Git com PyDriller) | Medio | Alinhamento direto com a disciplina |
| 2 | Predicao de Evasao Escolar / Academica | Baixa a Alta (UCI, OULAD ou INEP) | Baixo-Medio | Alto impacto social e bases publicas ricas |
| 3 | Aprovacao/Atraso de Pull Requests | Media-Alta (API GitHub / limpeza) | Medio | Demo ao vivo com PRs reais |
| 4 | Atraso de Entregas (Olist) | Alta (joins + features espaciais/temporais) | Medio | Pipeline de dados muito robusto |
| 5 | Deteccao de Fraude / Risco de Credito | Media (desbalanceamento + leakage) | Baixo-Medio | Discussao forte de metricas e threshold |
