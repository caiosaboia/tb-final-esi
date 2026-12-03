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

## Escopo Inicial e Documentacao

Este repositorio contem apenas o planejamento inicial (sem implementacao de codigo nesta etapa):

- [Propostas de Problemas de Machine Learning](docs/propostas-problemas.md) — 5 opcoes avaliadas para escolha do grupo (incluindo PMS e Evasao Escolar).
- [Pesquisa de Bases Publicas — Evasao Escolar](docs/pesquisa-evasao-escolar.md) — levantamento de bases abertas (UCI, OULAD, INEP/Base dos Dados) com comparativo e recomendacao.
- [Divisao do Trabalho em 5 Partes](docs/divisao-equipe.md) — distribuicao equilibrada para os 5 integrantes, cobrindo os 3 modulos e a preparacao para a arguicao oral.
- [System Design (5 Vertentes)](docs/system-design.md) — arquitetura ponta a ponta, fronteiras de responsabilidade, contratos entre modulos e fluxo paralelo de desenvolvimento.

## Proximos Passos

1. Escolher em grupo qual das 5 propostas de problema de ML sera adotada.
2. Atribuir cada uma das 5 partes a um integrante e adicionar os colaboradores no repositorio.
3. Definir a stack padrao (ex.: Python, scikit-learn/LightGBM, FastAPI) e iniciar a implementacao dos modulos.
