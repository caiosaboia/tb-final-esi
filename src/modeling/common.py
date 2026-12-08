#Utilidades comuns da Parte 3 (Pipeline de Modelos).

#Este modulo não é dependente do MLflow. Ele concentra o que todos os experimentos
#compartilham: leitura dos splits da camada `processed`, construcao do
#pre-processador a partir do contrato `contracts/feature_schema.json` e o
#calculo das metricas de avaliacao.

#Classe positiva: Dropout (target = 1).

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
PROCESSED_DIR = RAIZ / "data" / "processed"
MANIFESTS_DIR = RAIZ / "data" / "manifests"
SCHEMA_PATH = RAIZ / "contracts" / "feature_schema.json"
PROCESSED_MANIFEST = MANIFESTS_DIR / "processed_v1.0.0.json"

PROCESSED_MANIFEST_RE = re.compile(r"^processed_v(\d+)\.(\d+)\.(\d+)\.json$")
RAW_MANIFEST_RE = re.compile(r"^raw_v(\d+)\.(\d+)\.(\d+)\.json$")

SPLITS = ("train", "val", "test")


def _parse_manifest_version(name: str, pattern: re.Pattern[str]) -> tuple[int, int, int] | None:
    match = pattern.match(name)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def listar_manifestos_processed(manifests_dir: Path = MANIFESTS_DIR) -> list[Path]:
    """Lista manifestos processed_vX.Y.Z.json ordenados por (major, minor, patch)."""
    manifests_path = Path(manifests_dir)
    if not manifests_path.is_dir():
        return []
    encontrados: list[tuple[tuple[int, int, int], Path]] = []
    for entry in manifests_path.iterdir():
        if not entry.is_file():
            continue
        ver = _parse_manifest_version(entry.name, PROCESSED_MANIFEST_RE)
        if ver is not None:
            encontrados.append((ver, entry))
    encontrados.sort(key=lambda item: item[0])
    return [item[1] for item in encontrados]


def resolver_manifesto_processed_mais_recente(manifests_dir: Path = MANIFESTS_DIR) -> Path:
    """Retorna o manifesto processed mais recente por semver (fallback processed_v1.0.0.json)."""
    manifestos = listar_manifestos_processed(manifests_dir)
    if manifestos:
        return manifestos[-1]
    return Path(manifests_dir) / "processed_v1.0.0.json"


def proxima_versao_minor(manifests_dir: Path = MANIFESTS_DIR) -> str:
    """Calcula o proximo bump minor (major, minor + 1, 0) ou '1.0.0' se nao houver manifestos."""
    manifestos = listar_manifestos_processed(manifests_dir)
    if not manifestos:
        return "1.0.0"
    ver = _parse_manifest_version(manifestos[-1].name, PROCESSED_MANIFEST_RE)
    assert ver is not None
    major, minor, _ = ver
    return f"{major}.{minor + 1}.0"


def carregar_schema(path: Path = SCHEMA_PATH) -> dict:
#Le o contrato de features (ordem, tipo e dtype de cada coluna)
    return json.loads(Path(path).read_text(encoding="utf-8"))


def nomes_por_tipo(schema: dict) -> dict[str, list[str]]:
    #Agrupa as features pelo tipo declarado no contrato.
    grupos: dict[str, list[str]] = {"numeric": [], "categorical": [], "binary": []}
    for f in schema["features"]:
        grupos[f["type"]].append(f["name"])
    return grupos


def carregar_split(
    nome: str,
    schema: dict | None = None,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.Series]:
    #Carrega um split (train/val/test) e devolve (X, y).

    #As colunas de X seguem exatamente a ordem do `feature_schema.json`.
    if nome not in SPLITS:
        raise ValueError(f"Split invalido: {nome!r}. Use um de {SPLITS}.")

    schema = schema or carregar_schema()
    caminho = Path(processed_dir) / f"{nome}.parquet"
    if not caminho.exists():
        raise FileNotFoundError(
            f"{caminho} nao encontrado. Gere a camada processed com:\n"
            "  uv run python scripts/extract.py\n"
            "  uv run python src/data_preparation/preprocess.py   (ou: uv run dvc repro)"
        )

    df = pd.read_parquet(caminho)
    colunas = [f["name"] for f in schema["features"]]
    alvo = schema["target"]["name"]

    faltando = [c for c in colunas + [alvo] if c not in df.columns]
    if faltando:
        raise ValueError(f"Colunas ausentes em {caminho.name}: {faltando}")

    return df[colunas], df[alvo].astype(int)


def carregar_todos(
    schema: dict | None = None, processed_dir: Path = PROCESSED_DIR
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    schema = schema or carregar_schema()
    return {s: carregar_split(s, schema, processed_dir) for s in SPLITS}


def construir_preprocessador(
    schema: dict | None = None, escalar_numericas: bool = True
) -> ColumnTransformer:
#Monta o ColumnTransformer a partir dos tipos do contrato.
#categorical: OneHotEncoder (codigos inteiros NAO tem ordem; ex.: `course`).
#numeric: StandardScaler (desligue com escalar_numericas=False para
#modelos baseados em arvore que nao precisam de escala).
#binary: passthrough (ja sao 0/1).

#Deve ser usado DENTRO de um sklearn Pipeline, para ser ajustado (fit)apenas no treino e evitar data leakage.
    
    schema = schema or carregar_schema()
    g = nomes_por_tipo(schema)

    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                g["categorical"],
            ),
            ("num", StandardScaler() if escalar_numericas else "passthrough", g["numeric"]),
            ("bin", "passthrough", g["binary"]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def calcular_metricas(
    y_true: pd.Series | np.ndarray,
    y_proba: np.ndarray,
    limiar: float = 0.5,
) -> dict[str, float]:
    y_true = np.asarray(y_true)
    y_pred = (np.asarray(y_proba) >= limiar).astype(int)

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "pr_auc": average_precision_score(y_true, y_proba),
    }


def imprimir_metricas(titulo: str, metricas: dict[str, float]) -> None:
    partes = " | ".join(f"{k}={v:.4f}" for k, v in metricas.items())
    print(f"[{titulo}] {partes}")
