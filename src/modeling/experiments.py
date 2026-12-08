"""Experimentos comparativos de 4 familias de modelos no MLflow Tracking local.

Execucao (na raiz do repositorio):
    python -m src.modeling.experiments
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
    resolver_manifesto_processed_mais_recente,
)

SEED = 42
EXPERIMENT_NAME = "evasao-academica-uci697"
REPORT_PATH = RAIZ / "artifacts" / "experiment_report.json"


def get_tracking_uri(raiz: Path = RAIZ) -> str:
    """Retorna o URI de tracking do MLflow (env HTTP/URI quando na raiz padrao, senao SQLite local)."""
    env_uri = os.environ.get("MLFLOW_TRACKING_URI", "").strip()
    if env_uri and Path(raiz).resolve() == RAIZ.resolve():
        return env_uri
    return f"sqlite:///{(Path(raiz) / 'mlflow.db').as_posix()}"


def configurar_mlflow(
    experiment_name: str = EXPERIMENT_NAME,
    raiz: Path = RAIZ,
) -> str:
    """Configura o MLflow Tracking (remoto HTTP ou SQLite + mlruns/ local) e seleciona o experimento."""
    raiz = Path(raiz)
    tracking_uri = get_tracking_uri(raiz)
    mlflow.set_tracking_uri(tracking_uri)

    is_remote = tracking_uri.startswith(("http://", "https://"))
    mlruns_dir = raiz / "mlruns"
    if not is_remote:
        mlruns_dir.mkdir(parents=True, exist_ok=True)

    if mlflow.get_experiment_by_name(experiment_name) is None:
        if is_remote:
            mlflow.create_experiment(experiment_name)
        else:
            mlflow.create_experiment(
                experiment_name,
                artifact_location=mlruns_dir.as_uri(),
            )
    mlflow.set_experiment(experiment_name)
    return tracking_uri


def carregar_linhagem(
    manifest_path: Path | None = None,
    raiz: Path = RAIZ,
) -> dict[str, str]:
    """Le versao e SHA-256 do split de treino a partir do manifesto processed mais recente."""
    if manifest_path is None:
        manifest_path = resolver_manifesto_processed_mais_recente(
            Path(raiz) / "data" / "manifests"
        )
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    return {
        "dataset_version": str(manifest["version"]),
        "dataset_train_sha256": str(manifest["splits"]["train"]["sha256"]),
    }


def construir_candidatos(seed: int = SEED) -> dict[str, tuple[bool, object, dict]]:
    """Define as 4 familias candidatas, flag de escala e hiperparametros."""
    return {
        "logistic_regression": (
            True,
            LogisticRegression(
                class_weight="balanced",
                max_iter=1000,
                random_state=seed,
            ),
            {"class_weight": "balanced", "max_iter": 1000, "random_state": seed},
        ),
        "random_forest": (
            False,
            RandomForestClassifier(
                class_weight="balanced",
                n_estimators=200,
                random_state=seed,
                n_jobs=-1,
            ),
            {
                "class_weight": "balanced",
                "n_estimators": 200,
                "random_state": seed,
                "n_jobs": -1,
            },
        ),
        "xgboost": (
            False,
            XGBClassifier(
                random_state=seed,
                eval_metric="logloss",
            ),
            {"random_state": seed, "eval_metric": "logloss"},
        ),
        "lightgbm": (
            False,
            LGBMClassifier(
                class_weight="balanced",
                random_state=seed,
                verbose=-1,
            ),
            {"class_weight": "balanced", "random_state": seed, "verbose": -1},
        ),
    }


def run_experiments(
    processed_dir: Path = PROCESSED_DIR,
    schema_path: Path = SCHEMA_PATH,
    manifest_path: Path | None = None,
    report_path: Path = REPORT_PATH,
    raiz: Path = RAIZ,
    seed: int = SEED,
) -> dict:
    """Treina e avalia as 4 familias em train/val, loga no MLflow e salva o relatorio."""
    schema = carregar_schema(schema_path)
    X_train, y_train = carregar_split("train", schema, processed_dir)
    X_val, y_val = carregar_split("val", schema, processed_dir)
    linhagem = carregar_linhagem(manifest_path=manifest_path, raiz=raiz)

    configurar_mlflow(EXPERIMENT_NAME, raiz)

    resultados: list[dict] = []
    for model_name, (escalar, estimator, model_params) in construir_candidatos(seed=seed).items():
        pipeline = Pipeline(
            steps=[
                ("prep", construir_preprocessador(schema, escalar_numericas=escalar)),
                ("clf", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_proba = pipeline.predict_proba(X_val)[:, 1]
        val_metrics = {k: float(v) for k, v in calcular_metricas(y_val, y_proba).items()}

        params_log = {
            "model_family": model_name,
            "escalar_numericas": escalar,
            **model_params,
        }

        with mlflow.start_run(run_name=model_name) as run:
            mlflow.set_tags(
                {
                    **linhagem,
                    "model_family": model_name,
                    "stage": "experiment",
                }
            )
            mlflow.log_params(params_log)
            mlflow.log_metrics(val_metrics)
            run_id = run.info.run_id

        imprimir_metricas(f"experiments/{model_name}/val", val_metrics)
        resultados.append(
            {
                "model_name": model_name,
                "mlflow_run_id": run_id,
                "params": params_log,
                "val_metrics": val_metrics,
            }
        )

    resultados.sort(
        key=lambda item: (
            item["val_metrics"]["f1"],
            item["val_metrics"]["roc_auc"],
            item["val_metrics"]["pr_auc"],
        ),
        reverse=True,
    )
    ranking = [
        {"rank": idx, **entry} for idx, entry in enumerate(resultados, start=1)
    ]

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "dataset_version": linhagem["dataset_version"],
        "dataset_train_sha256": linhagem["dataset_train_sha256"],
        "selection_metric": "f1",
        "tie_breakers": ["roc_auc", "pr_auc"],
        "champion_model": ranking[0]["model_name"],
        "ranking": ranking,
    }

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_name(f"{report_path.name}.tmp")
    report_tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(report_tmp, report_path)
    return report


def main(seed: int = SEED) -> None:
    report = run_experiments(seed=seed)
    print(f"Modelo campeao selecionado: {report['champion_model']}")
    print(f"Relatorio salvo em: {REPORT_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Executa experimentos comparativos de 4 familias no MLflow."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Seed aleatoria para os estimadores.",
    )
    args = parser.parse_args()
    main(seed=args.seed)
