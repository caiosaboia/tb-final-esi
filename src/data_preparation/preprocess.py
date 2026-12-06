"""Camada processed: recorte (Dropout x Graduate, 30 features).

Execucao:  python src/data_preparation/preprocess.py
So transformacoes SEM estado (sem fit) acontecem aqui. Scaler, encoder e imputer
ficam no Pipeline do modelo, ajustados apenas no treino.
"""

from pathlib import Path

import pandas as pd
import yaml

RAIZ = Path(__file__).resolve().parents[2]
RAW_CSV = RAIZ / "data" / "raw" / "data.csv"

TARGET_RAW = "Target"
TARGET = "target"

# (nome_raw, nome_snake_case, tipo, dtype) -> 30 features ate o 1o semestre.
FEATURES = [
    ("Marital status", "marital_status", "categorical", "int64"),
    ("Application mode", "application_mode", "categorical", "int64"),
    ("Application order", "application_order", "numeric", "int64"),
    ("Course", "course", "categorical", "int64"),
    ("Daytime/evening attendance", "daytime_evening_attendance", "binary", "int64"),
    ("Previous qualification", "previous_qualification", "categorical", "int64"),
    ("Previous qualification (grade)", "previous_qualification_grade", "numeric", "float64"),
    ("Nacionality", "nationality", "categorical", "int64"),  # typo original da UCI
    ("Mother's qualification", "mothers_qualification", "categorical", "int64"),
    ("Father's qualification", "fathers_qualification", "categorical", "int64"),
    ("Mother's occupation", "mothers_occupation", "categorical", "int64"),
    ("Father's occupation", "fathers_occupation", "categorical", "int64"),
    ("Admission grade", "admission_grade", "numeric", "float64"),
    ("Displaced", "displaced", "binary", "int64"),
    ("Educational special needs", "educational_special_needs", "binary", "int64"),
    ("Debtor", "debtor", "binary", "int64"),
    ("Tuition fees up to date", "tuition_fees_up_to_date", "binary", "int64"),
    ("Gender", "gender", "binary", "int64"),
    ("Scholarship holder", "scholarship_holder", "binary", "int64"),
    ("Age at enrollment", "age_at_enrollment", "numeric", "int64"),
    ("International", "international", "binary", "int64"),
    ("Curricular units 1st sem (credited)", "cu_1st_credited", "numeric", "int64"),
    ("Curricular units 1st sem (enrolled)", "cu_1st_enrolled", "numeric", "int64"),
    ("Curricular units 1st sem (evaluations)", "cu_1st_evaluations", "numeric", "int64"),
    ("Curricular units 1st sem (approved)", "cu_1st_approved", "numeric", "int64"),
    ("Curricular units 1st sem (grade)", "cu_1st_grade", "numeric", "float64"),
    ("Curricular units 1st sem (without evaluations)", "cu_1st_without_evaluations", "numeric", "int64"),
    ("Unemployment rate", "unemployment_rate", "numeric", "float64"),
    ("Inflation rate", "inflation_rate", "numeric", "float64"),
    ("GDP", "gdp", "numeric", "float64"),
]
NOMES = [f[1] for f in FEATURES]
assert len(FEATURES) == 30

def carregar_raw() -> pd.DataFrame:
    cabecalho = RAW_CSV.read_text(encoding="utf-8-sig").splitlines()[0]
    sep = ";" if ";" in cabecalho else ","
    df = pd.read_csv(RAW_CSV, sep=sep, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    df = df.rename(columns={"Marital Status": "Marital status"})  # a UCI usa S maiusculo
    return df

def limpar(df: pd.DataFrame, p: dict) -> pd.DataFrame:
    """Recorte da Parte 1 + validacoes. Sem estatistica aprendida dos dados."""
    n0 = len(df)
    df = df[df[TARGET_RAW].isin(p["classes_mantidas"])].copy()  # remove Enrolled
    n1 = len(df)

    faltando = [f[0] for f in FEATURES if f[0] not in df.columns]
    assert not faltando, f"Colunas esperadas nao encontradas no raw: {faltando}"

    # Seleciona SOMENTE as 30 features (descarta as 6 'Curricular units 2nd sem')
    df = df[[f[0] for f in FEATURES] + [TARGET_RAW]]
    df.columns = NOMES + [TARGET_RAW]

    assert df[NOMES].isna().sum().sum() == 0, "Ha valores ausentes: defina a estrategia"

    df = df.astype({f[1]: f[3] for f in FEATURES})
    df[TARGET] = (df[TARGET_RAW] == p["classe_positiva"]).astype("int8")
    df = df.drop(columns=TARGET_RAW)

    # Duplicatas ANTES do split: senao a mesma linha pode cair em treino e teste (leakage)
    n2 = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"raw={n0} | apos filtro Target={n1} | apos dedup={len(df)} (removidas {n2 - len(df)})")
    return df

def main():
    p = yaml.safe_load((RAIZ / "params.yaml").read_text(encoding="utf-8"))["prepare"]
    df = limpar(carregar_raw(), p)
    print(df.shape)
    print(df.dtypes.to_string())
    print(df["target"].value_counts())
    print("% Dropout:", round(df["target"].mean(), 3))


if __name__ == "__main__":
    main()