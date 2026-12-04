# Racional de recorte dos dados

## Base escolhida

Usamos a base *Predict Students' Dropout and Academic Success* (UCI, ID 697), com dados de estudantes do ensino superior de Portugal: 4.424 alunos, 36 atributos e a coluna `Target`.

Escolhi essa base porque era a opção mais simples para o nosso prazo: uma URL única, sem credenciais e sem ETL pesado. Ela também permite uma API fácil de entender, que recebe o perfil do aluno e retorna a probabilidade de evasão.

## Quais alunos entram

Entram os alunos com `Target` igual a `Dropout` ou `Graduate`. Os alunos `Enrolled` saem.

Perder esses dados é uma desvantagem considerável, mas preferi um problema mais simples e fácil de entender. Além disso, quem ainda está matriculado não tem um final conhecido.

## Quando o modelo faz a previsão

Depois do 1º semestre. Nesse momento já existem informações do desempenho do aluno, como notas e disciplinas aprovadas, para o sistema avaliar o risco e emitir um aviso.

Por isso, entram os dados de entrada e do 1º semestre, e saem as 6 colunas do 2º semestre (`Curricular units 2nd sem ...`). Ficam 30 atributos.

## Dados brutos e recorte

O arquivo em `data/raw/` fica completo, sem nenhum filtro. O recorte descrito aqui deve ser aplicado na etapa de limpeza (Parte 2).

## Limitação

Os dados são de Portugal, então os resultados não valem automaticamente para estudantes brasileiros.
