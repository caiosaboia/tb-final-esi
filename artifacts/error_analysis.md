# Analise de Erros e Interpretabilidade SHAP — Modelo Campeao

## 1. Resumo do Modelo Campeao e Protocolo de Avaliacao

- **Modelo campeao**: `lightgbm` (`v1.0.0`)
- **MLflow Run ID**: `f882467151494d49b16151e97006fcd5`
- **Versao do dataset (`processed`)**: `1.0.0` (`test.parquet` com `n = 545` estudantes)
- **Decision threshold aplicado (travado em `val`)**: `0.55`
- **Melhores hiperparametros (`val`)**: `{"learning_rate": 0.03, "max_depth": -1, "n_estimators": 300, "num_leaves": 15}`
- **Artefato visual SHAP**: `artifacts/shap_summary.png`

### Metricas Finais no Conjunto `test`

| Metrica | Valor |
| --- | --- |
| Accuracy | `0.8991` |
| Precision (`Dropout=1`) | `0.8762` |
| Recall (`Dropout=1`) | `0.8638` |
| F1-Score (`Dropout=1`) | `0.8700` |
| ROC-AUC | `0.9529` |
| PR-AUC | `0.9447` |
| Specificity (`Graduate=0`) | `0.9217` |

---

## 2. Matriz de Confusao no Split `test` (`threshold = 0.55`)

Distribuicao real no conjunto de teste: **213 `Dropout` (1)** e **332 `Graduate` (0)** (total = **545**).

- **TP (Verdadeiros Positivos)**: `184` (33.76% do total)
- **FP (Falsos Positivos)**: `26` (4.77% do total; `FPR = 0.0783`)
- **TN (Verdadeiros Negativos)**: `306` (56.15% do total)
- **FN (Falsos Negativos)**: `29` (5.32% do total; `FNR = 0.1362`)

| Real \ Predito | Predito `Graduate (0)` | Predito `Dropout (1)` | Total Real |
| --- | --- | --- | --- |
| **Real `Graduate (0)`** | **TN = 306** | **FP = 26** | **332** |
| **Real `Dropout (1)`** | **FN = 29** | **TP = 184** | **213** |
| **Total Predito** | **335** | **210** | **545** |

---

## 3. Top 10 Features Mais Impactantes por `mean(|SHAP|)`

Valores SHAP calculados sobre `X_test` transformado pelo `ColumnTransformer` (`prep.get_feature_names_out()`) em relacao a classe positiva `Dropout = 1`:

| Rank | Feature | `mean(|SHAP|)` | `mean(SHAP)` | `Corr(valor, SHAP)` | Direcao predominante no risco |
| --- | --- | --- | --- | --- | --- |
| 1 | `cu_1st_approved` | `1.9502` | `-0.0268` | `-0.896` | Valores maiores reduzem risco de Dropout (-) |
| 2 | `tuition_fees_up_to_date` | `0.4810` | `-0.0006` | `-0.974` | Valores maiores reduzem risco de Dropout (-) |
| 3 | `cu_1st_enrolled` | `0.2976` | `+0.0831` | `+0.506` | Valores maiores aumentam risco de Dropout (+) |
| 4 | `cu_1st_grade` | `0.2899` | `+0.0393` | `-0.672` | Valores maiores reduzem risco de Dropout (-) |
| 5 | `scholarship_holder` | `0.2640` | `+0.0093` | `-0.940` | Valores maiores reduzem risco de Dropout (-) |
| 6 | `age_at_enrollment` | `0.2620` | `+0.0070` | `+0.845` | Valores maiores aumentam risco de Dropout (+) |
| 7 | `unemployment_rate` | `0.2217` | `-0.0316` | `+0.904` | Valores maiores aumentam risco de Dropout (+) |
| 8 | `admission_grade` | `0.1995` | `-0.0201` | `+0.061` | Valores maiores aumentam risco de Dropout (+) |
| 9 | `gender` | `0.1427` | `+0.0148` | `+0.879` | Valores maiores aumentam risco de Dropout (+) |
| 10 | `debtor` | `0.1236` | `-0.0032` | `+0.944` | Valores maiores aumentam risco de Dropout (+) |

> **Nota de aditividade SHAP por feature original do contrato (`contracts/feature_schema.json`)**: somando os efeitos das dummies One-Hot de cada variavel categorica, o top 10 agregado no espaco original de 30 features e: `cu_1st_approved` (`1.9502`), `tuition_fees_up_to_date` (`0.4810`), `cu_1st_enrolled` (`0.2976`), `cu_1st_grade` (`0.2899`), `scholarship_holder` (`0.2640`), `age_at_enrollment` (`0.2620`), `course` (`0.2555`), `unemployment_rate` (`0.2217`), `admission_grade` (`0.1995`), `gender` (`0.1427`).

---

## 4. Comparacao de Perfis por Quadrante (`TP`, `FP`, `TN`, `FN`)

Medias das variaveis-chave do 1o semestre e socioeconomicas em cada quadrante da matriz de confusao:

| Quadrante | `n` | `P(Dropout)` media | `cu_1st_approved` | `cu_1st_enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `scholarship_holder` | `debtor` | `age_at_enrollment` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **TP** | 184 | `0.9375` | `1.93` | `5.91` | `6.42` | `0.6467` | `0.0707` | `0.2609` | `26.38` |
| **FP** | 26 | `0.6809` | `3.88` | `5.35` | `8.97` | `0.9615` | `0.1154` | `0.0385` | `25.15` |
| **TN** | 306 | `0.1235` | `6.46` | `6.87` | `12.71` | `0.9935` | `0.3595` | `0.0327` | `21.78` |
| **FN** | 29 | `0.2419` | `5.86` | `6.52` | `11.54` | `0.9655` | `0.1724` | `0.0345` | `21.10` |

---

## 5. Perfil de Falsos Positivos (`FP = 26`) — Alerta Preventivo em Alunos Resilientes

**Diagnostico do erro**: Os Falsos Positivos (`Real = Graduate`, `Predito = Dropout`) correspondem a estudantes que apresentaram sinais reais de vulnerabilidade academica no 1o semestre (media de `3.88` aprovacoes contra `6.46` nos `TN`, nota media `8.97` contra `12.71` nos `TN`, menor proporcao de bolsistas e idade media de ingresso mais elevada de `25.15` anos), mas recuperaram o desempenho nos semestres subsequentes e se graduaram.

### Casos Representativos de Falsos Positivos (maior confianca `P(Dropout)`)

| Linha `test` | `P(Dropout)` | `cu_1st_approved` / `enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `age_at_enrollment` | Principais drivers SHAP locais |
| --- | --- | --- | --- | --- | --- | --- |
| `407` | `0.9948` | `2` / `11` | `15.00` | `1` | `53` | `cu_1st_approved` (+3.533), `cu_1st_enrolled` (+0.670), `age_at_enrollment` (+0.665) |
| `189` | `0.8772` | `4` / `6` | `10.50` | `1` | `20` | `cu_1st_approved` (+0.798), `mothers_qualification_34` (+0.658), `cu_1st_grade` (+0.499) |
| `166` | `0.8688` | `5` / `6` | `12.60` | `1` | `19` | `course_9853` (+1.727), `cu_1st_enrolled` (+0.388), `tuition_fees_up_to_date` (-0.273) |
| `121` | `0.8484` | `3` / `5` | `13.33` | `1` | `20` | `cu_1st_approved` (+1.829), `course_9119` (+1.022), `cu_1st_grade` (-0.390) |
| `513` | `0.8175` | `0` / `0` | `0.00` | `1` | `19` | `cu_1st_approved` (+2.639), `cu_1st_enrolled` (-1.061), `cu_1st_grade` (+0.457) |

---

## 6. Perfil de Falsos Negativos (`FN = 29`) — Evasao Tardia Pos-1o Semestre

**Diagnostico do erro**: Os Falsos Negativos (`Real = Dropout`, `Predito = Graduate`) exibem um perfil de 1o semestre praticamente indistinguivel dos alunos que se formam (`TN`): media de `5.86` disciplinas aprovadas em `6.52` matriculadas, nota media `11.54`, `96.55%` de adimplencia e idade media de `21.10` anos. Como o *prediction point* ocorre estritamente ao final do 1o semestre (as 6 variaveis do 2o semestre foram removidas na Parte 2 para impedir *data leakage*), eventos pessoais, financeiros ou academicos que desencadeiam a evasao a partir do 2o semestre nao deixam rastro nas features disponiveis no momento da inferencia.

### Casos Representativos de Falsos Negativos (menor probabilidade atribuida `P(Dropout)`)

| Linha `test` | `P(Dropout)` | `cu_1st_approved` / `enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `age_at_enrollment` | Principais drivers SHAP locais |
| --- | --- | --- | --- | --- | --- | --- |
| `158` | `0.0296` | `6` / `7` | `12.52` | `1` | `18` | `cu_1st_approved` (-1.824), `unemployment_rate` (-0.581), `tuition_fees_up_to_date` (-0.269) |
| `71` | `0.0340` | `4` / `5` | `13.00` | `1` | `18` | `cu_1st_enrolled` (-0.616), `tuition_fees_up_to_date` (-0.466), `admission_grade` (-0.445) |
| `523` | `0.0725` | `6` / `8` | `13.78` | `1` | `19` | `cu_1st_approved` (-1.670), `unemployment_rate` (-0.502), `cu_1st_enrolled` (+0.376) |
| `174` | `0.0779` | `12` / `12` | `12.33` | `1` | `19` | `cu_1st_approved` (-2.192), `cu_1st_credited` (+0.341), `scholarship_holder` (+0.256) |
| `40` | `0.0895` | `6` / `6` | `13.00` | `1` | `18` | `cu_1st_approved` (-1.646), `unemployment_rate` (-0.556), `fathers_occupation_4` (+0.286) |

---

## 7. Sintese para Arguicao Oral (10/12)

1. **Coerencia de dominio do SHAP**: `cu_1st_approved` domina com folga a explicabilidade global, seguida por `tuition_fees_up_to_date`, confirmando que a aprovacao efetiva em creditos no 1o semestre e a regularidade financeira sao os dois pilares preditivos precoces da retencao universitaria.
2. **Assimetria operacional de custos (`FP` vs `FN`)**: Em gestao de permanencia estudantil, um `FP` (`26` casos) gera apenas uma acao preventiva leve (tutoria/contato da coordenacao com um aluno que ja apresentava baixo aproveitamento inicial), enquanto um `FN` (`29` casos) representa evasao sem alerta previo.
3. **Escolha isenta do `decision_threshold = 0.55`**: O limiar foi otimizado exclusivamente no split `val` para maximizar `F1`, preservando alta precisao (`87.62%`) sem sacrificar sensibilidade (`86.38%`) e avaliado uma unica vez em `test` (`F1 = 0.8700`, `ROC-AUC = 0.9529`).
4. **Fronteira informacional anti-leakage**: A existencia residual de Falsos Negativos com notas altas no 1o semestre comprova a integridade temporal do pipeline — sem as colunas do 2o semestre, o modelo nao 'espia o futuro' e reflete fielmente a capacidade preditiva ao fim do 1o periodo letivo.
