"""Testes de integracao do pipeline de modelagem (Parte 3 - MLflow, Campeao e Binario)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import mlflow
import pytest

from src.modeling import experiments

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
