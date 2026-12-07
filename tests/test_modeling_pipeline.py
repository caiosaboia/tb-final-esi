"""Testes de integracao do pipeline de modelagem (Parte 3 - MLflow, Campeao e Binario)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.modeling import experiments, train_champion
from src.modeling.common import carregar_schema, carregar_split

RAIZ = Path(__file__).resolve().parents[1]
METRIC_KEYS = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
EXPECTED_FAMILIES = {"logistic_regression", "random_forest", "xgboost", "lightgbm"}


def test_gitignore_mlflow_and_artifacts():
    """C3: .gitignore ignora mlruns/, mlflow.db e artifacts/*.joblib mas rastreia JSON/MD/PNG."""
    ignored_paths = [
        "mlruns/",
        "mlflow.db",
        "artifacts/model.joblib",
    ]
    for path in ignored_paths:
        res = subprocess.run(
            ["git", "check-ignore", path],
            cwd=RAIZ,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{path} deveria ser ignorado pelo .gitignore"

    tracked_paths = [
        "artifacts/experiment_report.json",
        "artifacts/model_metadata.json",
        "artifacts/error_analysis.md",
        "artifacts/shap_summary.png",
    ]
    for path in tracked_paths:
        res = subprocess.run(
            ["git", "check-ignore", path],
            cwd=RAIZ,
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"{path} nao deve ser ignorado pelo .gitignore"


def test_experiment_report_four_families_ranked():
    """C4: experiment_report.json ranqueia as 4 familias por F1 em val com linhagem e runs no MLflow."""
    report_path = RAIZ / "artifacts" / "experiment_report.json"
    assert report_path.exists(), "artifacts/experiment_report.json nao encontrado"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(
        (RAIZ / "data" / "manifests" / "processed_v1.0.0.json").read_text(encoding="utf-8")
    )

    assert report["dataset_version"] == manifest["version"]
    assert report["dataset_train_sha256"] == manifest["splits"]["train"]["sha256"]
    assert report["selection_metric"] == "f1"

    ranking = report["ranking"]
    assert len(ranking) == 4
    assert {item["model_name"] for item in ranking} == EXPECTED_FAMILIES
    assert report["champion_model"] == ranking[0]["model_name"]

    scores = []
    client = mlflow.tracking.MlflowClient(tracking_uri=experiments.get_tracking_uri(RAIZ))
    for expected_rank, entry in enumerate(ranking, start=1):
        assert entry["rank"] == expected_rank
        assert entry["mlflow_run_id"]
        assert isinstance(entry["params"], dict) and entry["params"]

        metrics = entry["val_metrics"]
        assert set(metrics) == METRIC_KEYS
        assert all(0.0 <= float(val) <= 1.0 for val in metrics.values())
        scores.append((metrics["f1"], metrics["roc_auc"], metrics["pr_auc"]))

        run = client.get_run(entry["mlflow_run_id"])
        assert set(run.data.metrics) == METRIC_KEYS
        assert run.data.tags["dataset_version"] == manifest["version"]
        assert run.data.tags["dataset_train_sha256"] == manifest["splits"]["train"]["sha256"]

    assert scores == sorted(scores, reverse=True)


def test_experiments_missing_train_parquet_raises(tmp_path):
    """Edge case: ausencia de train.parquet falha rapido com FileNotFoundError orientando extract/preprocess."""
    with pytest.raises(FileNotFoundError) as exc_info:
        experiments.run_experiments(
            processed_dir=tmp_path,
            report_path=tmp_path / "artifacts" / "experiment_report.json",
            raiz=tmp_path,
        )
    msg = str(exc_info.value)
    assert "extract.py" in msg
    assert "preprocess.py" in msg


def test_model_metadata_contract_and_threshold():
    """C5: model_metadata.json contem contrato completo, threshold em [0.10, 0.90], run_id MLflow e metricas."""
    metadata_path = RAIZ / "artifacts" / "model_metadata.json"
    report_path = RAIZ / "artifacts" / "experiment_report.json"
    assert metadata_path.exists(), "artifacts/model_metadata.json nao encontrado"
    assert report_path.exists(), "artifacts/experiment_report.json nao encontrado"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    schema = carregar_schema()
    manifest = json.loads(
        (RAIZ / "data" / "manifests" / "processed_v1.0.0.json").read_text(encoding="utf-8")
    )

    assert metadata["model_name"] == report["champion_model"]
    assert metadata["model_version"] == "1.0.0"
    assert metadata["mlflow_run_id"]
    assert 0.10 <= float(metadata["decision_threshold"]) <= 0.90
    assert isinstance(metadata["best_params"], dict) and metadata["best_params"]
    assert metadata["dataset_version"] == manifest["version"]
    assert metadata["dataset_sha256"] == manifest["splits"]["train"]["sha256"]
    assert metadata["features"] == [f["name"] for f in schema["features"]]
    assert len(metadata["features"]) == 30

    for split_key in ("val_metrics", "test_metrics"):
        assert set(metadata[split_key]) == METRIC_KEYS
        assert all(0.0 <= float(v) <= 1.0 for v in metadata[split_key].values())

    client = mlflow.tracking.MlflowClient(tracking_uri=experiments.get_tracking_uri(RAIZ))
    run = client.get_run(metadata["mlflow_run_id"])
    assert run.data.tags["stage"] == "champion"
    assert run.data.tags["dataset_version"] == manifest["version"]
    assert "test_f1" in run.data.metrics
    assert "val_f1" in run.data.metrics


def test_model_joblib_inference_and_unseen_categories():
    """C6: artifacts/model.joblib carrega via joblib e prediz probabilidades validas mesmo com categorias ineditas."""
    model_path = RAIZ / "artifacts" / "model.joblib"
    assert model_path.exists(), "artifacts/model.joblib nao encontrado"

    pipeline = joblib.load(model_path)
    schema = carregar_schema()
    X_test, _ = carregar_split("test", schema)
    amostra = X_test.head(5).copy()

    probas = pipeline.predict_proba(amostra)
    assert probas.shape == (5, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert np.allclose(probas.sum(axis=1), 1.0)

    # Categorias ineditas nao vistas no treino devem ser tratadas sem excecao
    inedito = amostra.copy()
    inedito["course"] = 99999
    inedito["application_mode"] = 88888
    inedito["marital_status"] = 77777
    probas_ineditas = pipeline.predict_proba(inedito)
    assert probas_ineditas.shape == (5, 2)
    assert np.all((probas_ineditas >= 0.0) & (probas_ineditas <= 1.0))


def test_train_champion_missing_report_raises(tmp_path):
    """C7: train_champion falha rapido com FileNotFoundError se experiment_report.json estiver ausente."""
    with pytest.raises(FileNotFoundError) as exc_info:
        train_champion.train_champion(
            report_path=tmp_path / "artifacts" / "experiment_report.json",
            processed_dir=tmp_path,
            model_path=tmp_path / "artifacts" / "model.joblib",
            metadata_path=tmp_path / "artifacts" / "model_metadata.json",
            raiz=tmp_path,
        )
    assert "python -m src.modeling.experiments" in str(exc_info.value)


def test_tunar_campeao_nao_depende_do_split_test():
    """Garante que tuning e otimizacao de threshold usam exclusivamente train e val."""
    schema = carregar_schema()
    X_train, y_train = carregar_split("train", schema)
    X_val, y_val = carregar_split("val", schema)

    pipeline, best_params, _, threshold, val_metrics = train_champion.tunar_campeao_em_val(
        champion_model="logistic_regression",
        schema=schema,
        X_train=X_train.head(120),
        y_train=y_train.head(120),
        X_val=X_val.head(60),
        y_val=y_val.head(60),
    )
    assert 0.10 <= threshold <= 0.90
    assert "C" in best_params
    assert set(val_metrics) == METRIC_KEYS
    assert pipeline.predict_proba(X_val.head(5)).shape == (5, 2)
