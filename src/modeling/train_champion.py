"""Treino do modelo campeao, tuning, threshold, registro no MLflow e exportacao.

Execucao (na raiz do repositorio):
    uv run python -m src.modeling.train_champion
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import joblib
import mlflow
from mlflow.tracking import MlflowClient
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.modeling.common import (
    PROCESSED_DIR,
    PROCESSED_MANIFEST,
    RAIZ,
    SCHEMA_PATH,
    calcular_metricas,
    carregar_schema,
    carregar_split,
    construir_preprocessador,
    imprimir_metricas,
)
from src.modeling.experiments import (
    EXPERIMENT_NAME,
    REPORT_PATH,
    SEED,
    carregar_linhagem,
    configurar_mlflow,
)

MODEL_VERSION = "1.0.0"
REGISTERED_MODEL_NAME = "evasao-academica-champion"
MODEL_PATH = RAIZ / "artifacts" / "model.joblib"
METADATA_PATH = RAIZ / "artifacts" / "model_metadata.json"

THRESHOLDS = [round(0.10 + 0.01 * i, 2) for i in range(81)]


def _construir_pipeline_candidato(
    model_name: str,
    params: dict,
    schema: dict,
    seed: int = SEED,
) -> tuple[bool, Pipeline]:
    """Instancia o Pipeline (preprocessador + estimador) para a familia escolhida."""
    if model_name == "logistic_regression":
        escalar = True
        estimator = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=seed,
            **params,
        )
    elif model_name == "random_forest":
        escalar = False
        estimator = RandomForestClassifier(
            class_weight="balanced",
            random_state=seed,
            n_jobs=-1,
            **params,
        )
    elif model_name == "xgboost":
        escalar = False
        estimator = XGBClassifier(
            random_state=seed,
            eval_metric="logloss",
            **params,
        )
    elif model_name == "lightgbm":
        escalar = False
        estimator = LGBMClassifier(
            class_weight="balanced",
            random_state=seed,
            verbose=-1,
            **params,
        )
    else:
        raise ValueError(f"Familia de modelo desconhecida: {model_name!r}")

    pipeline = Pipeline(
        steps=[
            ("prep", construir_preprocessador(schema, escalar_numericas=escalar)),
            ("clf", estimator),
        ]
    )
    return escalar, pipeline


def _grade_hiperparametros(model_name: str) -> list[dict]:
    """Retorna grade enxuta e deterministica de hiperparametros por familia."""
    grades = {
        "logistic_regression": {"C": [0.01, 0.1, 1.0, 10.0]},
        "random_forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5],
        },
        "xgboost": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.03, 0.05, 0.1],
            "max_depth": [3, 5, 7],
        },
        "lightgbm": {
            "n_estimators": [100, 200, 300],
            "learning_rate": [0.03, 0.05, 0.1],
            "num_leaves": [15, 31],
            "max_depth": [-1, 6],
        },
    }
    if model_name not in grades:
        raise ValueError(f"Familia de modelo desconhecida: {model_name!r}")
    return list(ParameterGrid(grades[model_name]))


def otimizar_threshold(
    y_val: pd.Series | np.ndarray,
    y_val_proba: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Otimiza limiar de decisao em [0.10, 0.90] (passo 0.01) maximizando F1 em val."""
    melhor_limiar = 0.5
    melhores_metricas: dict[str, float] | None = None
    melhor_chave = (-1.0, -1.0, -1.0)

    for limiar in THRESHOLDS:
        metricas = {
            k: float(v) for k, v in calcular_metricas(y_val, y_val_proba, limiar=limiar).items()
        }
        chave = (metricas["f1"], metricas["precision"], -abs(limiar - 0.5))
        if chave > melhor_chave:
            melhor_chave = chave
            melhor_limiar = limiar
            melhores_metricas = metricas

    assert melhores_metricas is not None
    return melhor_limiar, melhores_metricas


def tunar_campeao_em_val(
    champion_model: str,
    schema: dict,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int = SEED,
) -> tuple[Pipeline, dict, bool, float, dict[str, float]]:
    """Seleciona hiperparametros e threshold exclusivamente em train/val."""
    melhor_pipeline: Pipeline | None = None
    melhores_params: dict = {}
    melhor_escalar = False
    melhor_limiar = 0.5
    melhores_metricas_val: dict[str, float] = {}
    melhor_pontuacao = (-1.0, -1.0, -1.0)

    for params in _grade_hiperparametros(champion_model):
        escalar, pipeline = _construir_pipeline_candidato(
            champion_model, params, schema, seed=seed
        )
        pipeline.fit(X_train, y_train)
        y_val_proba = pipeline.predict_proba(X_val)[:, 1]
        limiar, metricas_val = otimizar_threshold(y_val, y_val_proba)

        pontuacao = (
            metricas_val["f1"],
            metricas_val["roc_auc"],
            metricas_val["pr_auc"],
        )
        if pontuacao > melhor_pontuacao:
            melhor_pontuacao = pontuacao
            melhor_pipeline = pipeline
            melhores_params = params
            melhor_escalar = escalar
            melhor_limiar = limiar
            melhores_metricas_val = metricas_val

    assert melhor_pipeline is not None
    return (
        melhor_pipeline,
        melhores_params,
        melhor_escalar,
        melhor_limiar,
        melhores_metricas_val,
    )


def train_champion(
    report_path: Path = REPORT_PATH,
    processed_dir: Path = PROCESSED_DIR,
    schema_path: Path = SCHEMA_PATH,
    manifest_path: Path | None = None,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    raiz: Path = RAIZ,
    seed: int = SEED,
) -> dict:
    """Executa tuning em val, avaliacao unica em test, log no MLflow e exportacao."""
    report_path = Path(report_path)
    if not report_path.exists():
        raise FileNotFoundError(
            f"{report_path} nao encontrado. Execute primeiro:\n"
            "  uv run python -m src.modeling.experiments"
        )

    report = json.loads(report_path.read_text(encoding="utf-8"))
    champion_model = report["champion_model"]

    schema = carregar_schema(schema_path)
    X_train, y_train = carregar_split("train", schema, processed_dir)
    X_val, y_val = carregar_split("val", schema, processed_dir)
    linhagem = carregar_linhagem(manifest_path=manifest_path, raiz=raiz)

    (
        pipeline,
        best_params,
        escalar,
        decision_threshold,
        val_metrics,
    ) = tunar_campeao_em_val(
        champion_model=champion_model,
        schema=schema,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        seed=seed,
    )

    # Avaliacao unica no split test com hiperparametros e threshold ja travados
    X_test, y_test = carregar_split("test", schema, processed_dir)
    y_test_proba = pipeline.predict_proba(X_test)[:, 1]
    test_metrics = {
        k: float(v)
        for k, v in calcular_metricas(y_test, y_test_proba, limiar=decision_threshold).items()
    }

    tracking_uri = configurar_mlflow(EXPERIMENT_NAME, raiz)
    with mlflow.start_run(run_name=f"champion-{champion_model}") as run:
        mlflow.set_tags(
            {
                "dataset_version": linhagem["dataset_version"],
                "dataset_train_sha256": linhagem["dataset_train_sha256"],
                "model_family": champion_model,
                "model_version": MODEL_VERSION,
                "stage": "champion",
            }
        )
        mlflow.log_params(
            {
                "model_family": champion_model,
                "escalar_numericas": escalar,
                "decision_threshold": decision_threshold,
                "random_state": seed,
                **best_params,
            }
        )
        mlflow.log_metrics(
            {
                **{f"val_{k}": v for k, v in val_metrics.items()},
                **{f"test_{k}": v for k, v in test_metrics.items()},
            }
        )
        mlflow.sklearn.log_model(
            pipeline,
            name="model",
            serialization_format="cloudpickle",
            registered_model_name=REGISTERED_MODEL_NAME,
        )
        mlflow_run_id = run.info.run_id

    registry_version: int | None = None
    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        matching = [int(mv.version) for mv in versions if mv.run_id == mlflow_run_id]
        if matching:
            registry_version = max(matching)
    except Exception:
        registry_version = None

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_tmp = model_path.with_name(f"{model_path.name}.tmp")
    joblib.dump(pipeline, model_tmp)
    os.replace(model_tmp, model_path)

    features = [f["name"] for f in schema["features"]]
    metadata = {
        "model_name": champion_model,
        "model_version": MODEL_VERSION,
        "registry_version": registry_version,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "mlflow_run_id": mlflow_run_id,
        "decision_threshold": decision_threshold,
        "best_params": best_params,
        "dataset_version": linhagem["dataset_version"],
        "dataset_sha256": linhagem["dataset_train_sha256"],
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "features": features,
    }

    metadata_path = Path(metadata_path)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_tmp = metadata_path.with_name(f"{metadata_path.name}.tmp")
    metadata_tmp.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    os.replace(metadata_tmp, metadata_path)

    imprimir_metricas(f"champion/{champion_model}/val", val_metrics)
    imprimir_metricas(f"champion/{champion_model}/test", test_metrics)
    return metadata


def main(seed: int = SEED) -> None:
    metadata = train_champion(seed=seed)
    print(
        f"Campeao '{metadata['model_name']}' v{metadata['model_version']} "
        f"(threshold={metadata['decision_threshold']:.2f}, run_id={metadata['mlflow_run_id']})"
    )
    print(f"Modelo salvo em: {MODEL_PATH}")
    print(f"Metadados salvos em: {METADATA_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Treina, tuna e registra o modelo campeao no MLflow."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed aleatoria para tuning e estimador campeao.",
    )
    args = parser.parse_args()
    main(seed=args.seed)
