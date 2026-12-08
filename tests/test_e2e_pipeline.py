"""Suite End-to-End (E2E) da cadeia de linhagem de artefatos e servidor HTTP Uvicorn real."""

from __future__ import annotations

import hashlib
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import joblib
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score

RAIZ = Path(__file__).resolve().parents[1]
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IEND = b"IEND\xaeB`\x82"


def _sha256_file(path: Path) -> str:
    """Calcula o digest SHA-256 hexadecimal de um arquivo em streaming."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _find_free_port() -> int:
    """Reserva temporariamente uma porta TCP livre em localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return int(sock.getsockname()[1])


def _load_real_profiles() -> tuple[dict, dict]:
    """Carrega dois perfis reais do split test (Alto Risco Dropout e Baixo Risco Graduate)."""
    schema = json.loads((RAIZ / "contracts" / "feature_schema.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(RAIZ / "data" / "processed" / "test.parquet")

    dropout_row = df[df["target"] == 1].sort_values(
        ["tuition_fees_up_to_date", "cu_1st_approved", "cu_1st_grade"],
        ascending=[True, True, True],
    ).iloc[0]
    graduate_row = df[df["target"] == 0].sort_values(
        ["tuition_fees_up_to_date", "cu_1st_approved", "cu_1st_grade"],
        ascending=[False, False, False],
    ).iloc[0]

    def _to_payload(row: pd.Series) -> dict:
        return {
            feat["name"]: int(row[feat["name"]]) if feat["dtype"] == "int64" else float(row[feat["name"]])
            for feat in schema["features"]
        }

    return _to_payload(dropout_row), _to_payload(graduate_row)


def test_e2e_artifact_lineage_chain():
    """Verifica toda a cadeia de integridade e linhagem SHA-256 de ponta a ponta."""
    raw_csv = RAIZ / "data" / "raw" / "data.csv"
    raw_manifest_path = RAIZ / "data" / "manifests" / "raw_v1.0.0.json"
    processed_manifest_path = RAIZ / "data" / "manifests" / "processed_v1.0.0.json"
    schema_path = RAIZ / "contracts" / "feature_schema.json"
    report_path = RAIZ / "artifacts" / "experiment_report.json"
    metadata_path = RAIZ / "artifacts" / "model_metadata.json"
    model_path = RAIZ / "artifacts" / "model.joblib"
    shap_png_path = RAIZ / "artifacts" / "shap_summary.png"
    error_md_path = RAIZ / "artifacts" / "error_analysis.md"

    for path in (
        raw_csv,
        raw_manifest_path,
        processed_manifest_path,
        schema_path,
        report_path,
        metadata_path,
        model_path,
        shap_png_path,
        error_md_path,
    ):
        assert path.is_file(), f"Artefato obrigatorio ausente: {path}"

    # 1. Raw CSV -> raw_v1.0.0.json
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))
    raw_csv_sha = _sha256_file(raw_csv)
    assert raw_manifest["linhas"] == 4424
    assert raw_manifest["colunas"] == 37
    assert raw_manifest["sha256"] == raw_csv_sha

    # 2. raw_v1.0.0.json -> processed_v1.0.0.json -> splits Parquet
    processed_manifest = json.loads(processed_manifest_path.read_text(encoding="utf-8"))
    lineage = processed_manifest["lineage"]
    assert lineage["raw_manifest"] == "data/manifests/raw_v1.0.0.json"
    assert lineage["raw_manifest_sha256"] == _sha256_file(raw_manifest_path)
    assert lineage["raw_data_sha256"] == raw_csv_sha
    assert lineage["raw_csv_sha256"] == raw_csv_sha

    # 3. processed_v1.0.0.json -> contracts/feature_schema.json + Parquets
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    feature_names = [feat["name"] for feat in schema["features"]]
    assert schema["n_features"] == 30
    assert processed_manifest["n_features"] == 30
    assert len(feature_names) == 30

    split_dfs: dict[str, pd.DataFrame] = {}
    for split_name in ("train", "val", "test"):
        split_info = processed_manifest["splits"][split_name]
        parquet_path = RAIZ / split_info["path"]
        assert parquet_path.is_file()
        assert _sha256_file(parquet_path) == split_info["sha256"]

        df = pd.read_parquet(parquet_path)
        split_dfs[split_name] = df
        assert len(df) == split_info["rows"]
        assert int((df["target"] == 1).sum()) == split_info["dropout_count"]
        assert list(df.columns) == feature_names + ["target"]
        assert str(df["target"].dtype) == schema["target"]["dtype"]

    train_sha = processed_manifest["splits"]["train"]["sha256"]

    # 4. processed -> experiment_report.json -> model_metadata.json
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dataset_version"] == processed_manifest["version"]
    assert report["dataset_train_sha256"] == train_sha
    assert len(report["ranking"]) == 4
    assert report["champion_model"] == report["ranking"][0]["model_name"] == "lightgbm"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["model_name"] == report["champion_model"]
    assert metadata["dataset_version"] == processed_manifest["version"]
    assert metadata["dataset_sha256"] == train_sha
    assert metadata["features"] == feature_names
    assert metadata["mlflow_run_id"]
    threshold = float(metadata["decision_threshold"])
    assert 0.10 <= threshold <= 0.90

    # 5. model.joblib -> reprodutibilidade de metricas em test.parquet
    pipeline = joblib.load(model_path)
    test_df = split_dfs["test"]
    X_test = test_df[feature_names]
    y_test = test_df["target"].to_numpy()
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    assert accuracy_score(y_test, y_pred) == pytest.approx(metadata["test_metrics"]["accuracy"], abs=1e-9)
    assert f1_score(y_test, y_pred) == pytest.approx(metadata["test_metrics"]["f1"], abs=1e-9)
    assert roc_auc_score(y_test, y_prob) == pytest.approx(metadata["test_metrics"]["roc_auc"], abs=1e-9)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    # 6. model_metadata.json + model.joblib -> shap_summary.png + error_analysis.md
    png_bytes = shap_png_path.read_bytes()
    assert len(png_bytes) > 10_000
    assert png_bytes.startswith(PNG_SIGNATURE)
    assert png_bytes.endswith(PNG_IEND)

    error_md = error_md_path.read_text(encoding="utf-8")
    assert metadata["mlflow_run_id"] in error_md
    assert metadata["model_name"] in error_md
    assert "artifacts/shap_summary.png" in error_md

    expected_cm = {"TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)}
    for label, expected_val in expected_cm.items():
        match = re.search(rf"\*\*{label}\b[^`]*`(\d+)`", error_md)
        assert match is not None, f"Contagem {label} nao encontrada em error_analysis.md"
        assert int(match.group(1)) == expected_val


def test_e2e_live_uvicorn_server_all_endpoints():
    """Sobe servidor Uvicorn real em porta livre e testa todos os endpoints via HTTP."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    metadata = json.loads((RAIZ / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    high_risk_payload, low_risk_payload = _load_real_profiles()

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.serving_api.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=str(RAIZ),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    try:
        # Aguarda servidor real responder 200 ok em /health (timeout ~25s)
        deadline = time.monotonic() + 25.0
        health_ready = None
        with httpx.Client(
            base_url=base_url,
            timeout=httpx.Timeout(10.0, connect=1.0),
            trust_env=False,
        ) as client:
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    stdout, stderr = proc.communicate(timeout=5)
                    pytest.fail(
                        f"Uvicorn encerrou prematuramente (code={proc.returncode}).\n"
                        f"STDOUT:\n{stdout}\nSTDERR:\n{stderr}"
                    )
                try:
                    resp = client.get("/health")
                    if resp.status_code == 200 and resp.json().get("status") == "ok":
                        health_ready = resp
                        break
                except (httpx.RequestError, ValueError):
                    pass
                time.sleep(0.25)

            assert health_ready is not None, f"Servidor Uvicorn nao respondeu 200 ok em {base_url}/health em 25s"

            # 1. GET /
            root_res = client.get("/")
            assert root_res.status_code == 200
            assert "text/html" in root_res.headers["content-type"]
            html = root_res.text
            for tab_id in ("tab-overview", "tab-data", "tab-experiments", "tab-simulator"):
                assert tab_id in html
            assert "/api/overview" in html

            # 2. GET /health
            health_res = client.get("/health")
            assert health_res.status_code == 200
            health_body = health_res.json()
            assert health_body["status"] == "ok"
            assert health_body["model_loaded"] is True
            assert health_body["model_name"] == "lightgbm"
            assert health_body["mlflow_run_id"] == metadata["mlflow_run_id"]

            # 3. GET /api/overview
            overview_res = client.get("/api/overview")
            assert overview_res.status_code == 200
            overview = overview_res.json()
            for key in (
                "raw_manifest",
                "processed_manifest",
                "experiments",
                "model_metadata",
                "error_summary",
            ):
                assert overview[key] is not None, f"Chave '{key}' veio None em /api/overview"
            assert overview["shap_image_available"] is True
            assert overview["model_metadata"]["mlflow_run_id"] == metadata["mlflow_run_id"]

            # 4. GET /api/artifacts/shap_summary.png
            shap_res = client.get("/api/artifacts/shap_summary.png")
            assert shap_res.status_code == 200
            assert shap_res.headers["content-type"] == "image/png"
            assert shap_res.content.startswith(PNG_SIGNATURE)

            # 5. POST /predict (Alto Risco + Baixo Risco)
            high_res = client.post("/predict", json=high_risk_payload)
            assert high_res.status_code == 200
            high_body = high_res.json()
            assert high_body["prediction"] == "Dropout"
            assert high_body["risk_level"] == "alto"
            assert high_body["target"] == 1

            low_res = client.post("/predict", json=low_risk_payload)
            assert low_res.status_code == 200
            low_body = low_res.json()
            assert low_body["prediction"] == "Graduate"
            assert low_body["risk_level"] == "baixo"
            assert low_body["target"] == 0

            # 6. POST /predict/batch
            batch_res = client.post(
                "/predict/batch",
                json={"students": [high_risk_payload, low_risk_payload]},
            )
            assert batch_res.status_code == 200
            batch_body = batch_res.json()
            assert batch_body["count"] == 2
            assert [item["prediction"] for item in batch_body["predictions"]] == [
                "Dropout",
                "Graduate",
            ]

            # 7. POST /predict com campo extra desconhecido -> 422
            invalid_res = client.post(
                "/predict",
                json={**high_risk_payload, "campo_desconhecido": 999},
            )
            assert invalid_res.status_code == 422

            # 8. GET /docs e GET /openapi.json
            docs_res = client.get("/docs")
            assert docs_res.status_code == 200
            assert "text/html" in docs_res.headers["content-type"]

            openapi_res = client.get("/openapi.json")
            assert openapi_res.status_code == 200
            paths = openapi_res.json()["paths"]
            for endpoint in (
                "/health",
                "/predict",
                "/predict/batch",
                "/api/overview",
                "/api/artifacts/shap_summary.png",
            ):
                assert endpoint in paths
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        if proc.stdout is not None:
            proc.stdout.close()
        if proc.stderr is not None:
            proc.stderr.close()


def test_github_actions_cicd_workflow_valid() -> None:
    """Valida a estrutura do workflow .github/workflows/ci-cd.yml (jobs ci e release)."""
    import yaml

    wf_path = RAIZ / ".github" / "workflows" / "ci-cd.yml"
    assert wf_path.exists(), "Workflow .github/workflows/ci-cd.yml nao encontrado"

    raw_text = wf_path.read_text(encoding="utf-8")
    wf = yaml.safe_load(raw_text)
    triggers = wf.get("on", wf.get(True))
    assert isinstance(triggers, dict)
    assert "push" in triggers and "pull_request" in triggers and "workflow_dispatch" in triggers
    assert "v*.*.*" in triggers["push"].get("tags", [])

    jobs = wf["jobs"]
    assert "ci" in jobs and "release" in jobs

    ci_steps_text = "\n".join(
        str(step.get("run", "")) + " " + str(step.get("uses", ""))
        for step in jobs["ci"]["steps"]
    )
    for token in (
        "astral-sh/setup-uv",
        "uv lock --check",
        "uv sync --frozen",
        "uv run python scripts/extract.py",
        "uv run python src/data_preparation/preprocess.py",
        "uv run python -m src.modeling.experiments",
        "uv run python -m src.modeling.train_champion",
        "uv run python -m src.modeling.interpretability",
        "uv run pytest -v",
        "actions/upload-artifact",
    ):
        assert token in ci_steps_text, f"Token ausente no job ci: {token}"

    release_job = jobs["release"]
    assert release_job.get("needs") == "ci"
    assert "refs/tags/v" in str(release_job.get("if", ""))
    assert release_job.get("permissions", {}).get("contents") == "write"

