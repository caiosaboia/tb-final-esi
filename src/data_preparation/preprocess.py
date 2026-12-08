"""Camada processed: recorte (Dropout x Graduate, 30 features).

Execucao:  uv run python src/data_preparation/preprocess.py
So transformacoes SEM estado (sem fit) acontecem aqui. Scaler, encoder e imputer
ficam no Pipeline do modelo, ajustados apenas no treino.
"""

from datetime import datetime, timezone
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import sys

import pandas as pd
from sklearn.model_selection import train_test_split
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

    # Duplicatas por features ANTES do split: evita leakage mesmo com rotulo conflitante
    n2 = len(df)
    dup_exatas = int(df.duplicated().sum())
    df = df.drop_duplicates(subset=NOMES, keep="first").reset_index(drop=True)
    removidas_total = n2 - len(df)
    dup_conflitantes = removidas_total - dup_exatas
    print(
        f"raw={n0} | apos filtro Target={n1} | apos dedup={len(df)} "
        f"(removidas {removidas_total}: {dup_exatas} exatas, {dup_conflitantes} conflitantes)"
    )
    return df

def _validar_split_sizes(val_size: float, test_size: float) -> None:
    if val_size <= 0 or test_size <= 0 or val_size + test_size >= 1.0:
        raise ValueError(
            f"Proporcoes invalidas: val_size={val_size}, test_size={test_size} "
            "(exige val_size > 0, test_size > 0 e val_size + test_size < 1.0)."
        )


def dividir_estratificado(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Divide o dataframe em treino, validacao e teste estratificados pelo target."""
    _validar_split_sizes(val_size, test_size)

    train_df, temp_df = train_test_split(
        df,
        test_size=val_size + test_size,
        stratify=df[TARGET],
        random_state=seed,
    )
    rel_test_size = test_size / (val_size + test_size)
    val_df, test_df = train_test_split(
        temp_df,
        test_size=rel_test_size,
        stratify=temp_df[TARGET],
        random_state=seed,
    )
    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
    )


def construir_feature_schema(p: dict) -> dict:
    """Constroi o contrato ordenado das 30 features e da coluna target."""
    positiva = p["classe_positiva"]
    mapping = {positiva: 1}
    for classe in p["classes_mantidas"]:
        if classe != positiva:
            mapping[classe] = 0

    return {
        "version": str(p["version"]),
        "n_features": len(FEATURES),
        "features": [
            {
                "name": nome,
                "raw_name": raw_nome,
                "type": tipo,
                "dtype": dtype,
            }
            for raw_nome, nome, tipo, dtype in FEATURES
        ],
        "target": {
            "name": TARGET,
            "raw_name": TARGET_RAW,
            "dtype": "int8",
            "positive_class": positiva,
            "mapping": mapping,
            "excluded_classes": ["Enrolled"],
        },
    }


def _sha256_arquivo(caminho: Path) -> str:
    return hashlib.sha256(caminho.read_bytes()).hexdigest()


def construir_manifesto(
    p: dict,
    raiz: Path,
    raw_csv: Path,
    counts: dict,
    splits: dict[str, tuple[Path, pd.DataFrame]],
) -> dict:
    """Constroi o manifesto de linhagem da camada processed."""
    raw_manifest_rel = p["raw_manifest"]
    raw_manifest_path = raiz / raw_manifest_rel
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))

    splits_info = {}
    for nome, (caminho, split_df) in splits.items():
        splits_info[nome] = {
            "path": f"data/processed/{caminho.name}",
            "rows": int(len(split_df)),
            "dropout_count": int(split_df[TARGET].sum()),
            "graduate_count": int((split_df[TARGET] == 0).sum()),
            "dropout_rate": round(float(split_df[TARGET].mean()), 6),
            "sha256": _sha256_arquivo(caminho),
        }

    return {
        "version": str(p["version"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "seed": int(p["seed"]),
        "classes_mantidas": list(p["classes_mantidas"]),
        "classe_positiva": p["classe_positiva"],
        "n_features": len(FEATURES),
        "split_params": {
            "val_size": float(p["split"]["val_size"]),
            "test_size": float(p["split"]["test_size"]),
        },
        "lineage": {
            "raw_manifest": raw_manifest_rel,
            "raw_manifest_sha256": _sha256_arquivo(raw_manifest_path),
            "raw_data_sha256": raw_manifest["sha256"],
            "raw_csv_sha256": _sha256_arquivo(raw_csv),
        },
        "counts": counts,
        "splits": splits_info,
    }


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.tmp")
    tmp_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, path)


def main(version: str | None = None, seed: int | None = None) -> None:
    if not RAW_CSV.exists():
        print(
            f"Erro: arquivo bruto nao encontrado em {RAW_CSV}. "
            "Execute primeiro: uv run python scripts/extract.py",
            file=sys.stderr,
        )
        sys.exit(1)

    p = yaml.safe_load((RAIZ / "params.yaml").read_text(encoding="utf-8"))["prepare"]
    if version is not None:
        if not re.fullmatch(r"\d+\.\d+\.\d+", str(version)):
            raise ValueError(
                f"Versao invalida: {version!r}. Use formato semver X.Y.Z (ex: 1.1.0)."
            )
        p["version"] = str(version)
    if seed is not None:
        p["seed"] = int(seed)

    val_size = float(p["split"]["val_size"])
    test_size = float(p["split"]["test_size"])
    seed_val = int(p["seed"])

    _validar_split_sizes(val_size, test_size)

    df_raw = carregar_raw()
    n_raw = len(df_raw)
    n_filtered = int(df_raw[TARGET_RAW].isin(p["classes_mantidas"]).sum())
    df = limpar(df_raw, p)

    train_df, val_df, test_df = dividir_estratificado(df, val_size, test_size, seed_val)

    processed_dir = RAIZ / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dfs = {"train": train_df, "val": val_df, "test": test_df}
    splits_saved: dict[str, tuple[Path, pd.DataFrame]] = {}
    for nome, split_df in splits_dfs.items():
        destino = processed_dir / f"{nome}.parquet"
        split_df.to_parquet(destino, index=False)
        splits_saved[nome] = (destino, split_df)

    schema_path = RAIZ / "contracts" / "feature_schema.json"
    schema = construir_feature_schema(p)
    _write_json_atomic(schema_path, schema)

    manifest_path = RAIZ / "data" / "manifests" / f"processed_v{p['version']}.json"
    counts = {
        "raw_rows": int(n_raw),
        "filtered_rows": int(n_filtered),
        "deduplicated_rows": int(len(df)),
        "duplicates_removed": int(n_filtered - len(df)),
    }
    manifesto = construir_manifesto(p, RAIZ, RAW_CSV, counts, splits_saved)
    _write_json_atomic(manifest_path, manifesto)

    for nome, (destino, split_df) in splits_saved.items():
        print(
            f"{nome}: {len(split_df)} linhas | "
            f"Dropout={split_df[TARGET].mean():.4f} | {destino}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera splits processed estratificados e manifesto versionado."
    )
    parser.add_argument(
        "--version",
        type=str,
        default=None,
        help="Versao semver do dataset processed (ex: 1.1.0).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed aleatoria para o split estratificado.",
    )
    args = parser.parse_args()
    main(version=args.version, seed=args.seed)