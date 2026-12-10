"""Testes de versionamento semver, endpoints de pipeline/versoes e topologia Docker."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
import re
import threading
from typing import Any

from fastapi.testclient import TestClient
import pytest
import yaml

from src.modeling.common import (
    proxima_versao_minor,
    resolver_manifesto_processed_mais_recente,
)
import src.pipeline.runner as runner_module
from src.pipeline.runner import (
    PIPELINE_STAGES,
    read_pipeline_state,
    run_pipeline,
    write_state_atomic,
)
import src.serving_api.app as app_module
from src.serving_api.app import create_app

RAIZ = Path(__file__).resolve().parents[1]


def test_docker_files_and_compose_topology():
    """Valida Dockerfile, .dockerignore e topologia de servicos no docker-compose.yml."""
    dockerfile_path = RAIZ / "Dockerfile"
    dockerignore_path = RAIZ / ".dockerignore"
    compose_path = RAIZ / "docker-compose.yml"

    assert dockerfile_path.is_file(), "Dockerfile ausente na raiz do repositorio"
    assert dockerignore_path.is_file(), ".dockerignore ausente na raiz do repositorio"
    assert compose_path.is_file(), "docker-compose.yml ausente na raiz do repositorio"

    dockerfile = dockerfile_path.read_text(encoding="utf-8")
    assert re.search(
        r"COPY\s+--from=ghcr\.io/astral-sh/uv:\d+\.\d+\.\d+\s+/uv", dockerfile
    ), "Dockerfile deve pinar a versao semver da imagem ghcr.io/astral-sh/uv"
    assert ":latest" not in dockerfile, "Dockerfile nao deve usar tag :latest"
    assert "libgomp1" in dockerfile
    assert "curl" in dockerfile
    assert "useradd" in dockerfile and "appuser" in dockerfile
    assert re.search(r"(?m)^USER\s+appuser\s*$", dockerfile)
    assert "PYTHONPATH" in dockerfile
    assert "MPLCONFIGDIR" in dockerfile
    assert "HEALTHCHECK" in dockerfile

    dockerignore = dockerignore_path.read_text(encoding="utf-8")
    for expected_entry in (
        ".git/",
        ".venv/",
        "mlruns/",
        "mlflow_store/",
        "mlflow.db",
        "artifacts/pipeline_state.json",
    ):
        assert expected_entry in dockerignore

    compose = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert isinstance(compose, dict) and "services" in compose
    services = compose["services"]
    assert set(services.keys()) == {"mlflow", "api", "pipeline"}

    mlflow_svc = services["mlflow"]
    api_svc = services["api"]
    pipeline_svc = services["pipeline"]

    # Portas expostas
    assert any("5000:5000" in str(p) for p in mlflow_svc.get("ports", []))
    assert any("${API_PORT:-8080}:8000" in str(p) for p in api_svc.get("ports", []))

    # MLflow 3.x: --allowed-hosts configurado para comunicacao interna e localhost
    mlflow_cmd = [str(part) for part in mlflow_svc.get("command", [])]
    assert "--allowed-hosts" in mlflow_cmd

    # Reuso de imagem no servico pipeline
    assert pipeline_svc.get("image") == "tb-final-esi-api"

    # Healthcheck no mlflow e depends_on com service_healthy em api e pipeline
    assert "healthcheck" in mlflow_svc and mlflow_svc["healthcheck"].get("test")
    assert api_svc["depends_on"]["mlflow"]["condition"] == "service_healthy"
    assert pipeline_svc["depends_on"]["mlflow"]["condition"] == "service_healthy"

    # Variavel MLFLOW_TRACKING_URI apontando para o servico interno mlflow:5000
    assert api_svc["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"
    assert pipeline_svc["environment"]["MLFLOW_TRACKING_URI"] == "http://mlflow:5000"

    # Profile sob demanda no servico pipeline
    assert "pipeline" in pipeline_svc.get("profiles", [])

    # Volumes de diretorios sem bind-mount de arquivo .db solto
    for svc_name, svc_cfg in services.items():
        for vol in svc_cfg.get("volumes", []):
            vol_str = str(vol)
            host_part = vol_str.split(":", 1)[0]
            assert not host_part.endswith(".db"), (
                f"Servico {svc_name} nao deve fazer bind-mount de arquivo .db solto: {vol_str}"
            )
    assert "./mlflow_store:/app/mlflow_store" in mlflow_svc.get("volumes", [])
    assert "./mlruns:/app/mlruns" in mlflow_svc.get("volumes", [])
    assert "./src:/app/src" in api_svc.get("volumes", [])
    assert "./src:/app/src" in pipeline_svc.get("volumes", [])


def test_semver_manifest_resolution_and_bump(tmp_path):
    """Testa ordenacao semver de manifestos processed e calculo de proxima versao minor."""
    manifests_a = tmp_path / "manifests_a"
    manifests_a.mkdir()
    for fname in (
        "processed_v1.0.0.json",
        "processed_v1.1.0.json",
        "processed_v1.10.0.json",
        "processed_vbad.json",
    ):
        (manifests_a / fname).write_text("{}", encoding="utf-8")

    latest = resolver_manifesto_processed_mais_recente(manifests_a)
    assert latest.name == "processed_v1.10.0.json"
    assert proxima_versao_minor(manifests_a) == "1.11.0"

    manifests_b = tmp_path / "manifests_b"
    manifests_b.mkdir()
    (manifests_b / "processed_v1.2.3.json").write_text("{}", encoding="utf-8")
    assert resolver_manifesto_processed_mais_recente(manifests_b).name == "processed_v1.2.3.json"
    assert proxima_versao_minor(manifests_b) == "1.3.0"

    manifests_empty = tmp_path / "manifests_empty"
    manifests_empty.mkdir()
    assert resolver_manifesto_processed_mais_recente(manifests_empty).name == "processed_v1.0.0.json"
    assert proxima_versao_minor(manifests_empty) == "1.0.0"


def test_api_versions_and_pipeline_status_idle(monkeypatch, tmp_path):
    """Testa GET /api/versions e GET /api/pipeline/status (idle sem pipeline_state.json)."""
    monkeypatch.setattr(
        app_module, "PIPELINE_STATE_PATH", tmp_path / "pipeline_state.json"
    )

    client = TestClient(create_app())

    versions_res = client.get("/api/versions")
    assert versions_res.status_code == 200
    vbody = versions_res.json()
    assert isinstance(vbody["raw_datasets"], list) and len(vbody["raw_datasets"]) >= 1
    assert (
        isinstance(vbody["processed_datasets"], list)
        and len(vbody["processed_datasets"]) >= 1
    )
    assert vbody["active_dataset_version"] == vbody["processed_datasets"][0]["version"]
    assert re.fullmatch(r"\d+\.\d+\.\d+", vbody["next_dataset_version"])
    assert isinstance(vbody["registry_versions"], list)

    status_res = client.get("/api/pipeline/status")
    assert status_res.status_code == 200
    sbody = status_res.json()
    assert sbody["status"] == "idle"
    assert sbody["run_id"] is None
    assert [stage["name"] for stage in sbody["stages"]] == list(PIPELINE_STAGES)
    assert all(stage["status"] == "pending" for stage in sbody["stages"])


def test_api_model_reload_and_degraded(tmp_path):
    """Testa POST /api/model/reload em modo saudavel (ok) e degradado (modelo ausente)."""
    ok_client = TestClient(create_app())
    ok_res = ok_client.post("/api/model/reload")
    assert ok_res.status_code == 200
    ok_body = ok_res.json()
    assert ok_body["status"] == "ok"
    assert ok_body["model_loaded"] is True
    assert ok_body["model_version"]
    assert ok_body["detail"] is None

    degraded_app = create_app(
        model_path=tmp_path / "missing.joblib",
        metadata_path=RAIZ / "artifacts" / "model_metadata.json",
    )
    degraded_client = TestClient(degraded_app)
    deg_res = degraded_client.post("/api/model/reload")
    assert deg_res.status_code == 200
    deg_body = deg_res.json()
    assert deg_body["status"] == "degraded"
    assert deg_body["model_loaded"] is False
    assert deg_body["detail"] is not None


def test_api_pipeline_run_202_409_and_422_validation(monkeypatch, tmp_path):
    """Testa validacao 422, disparo assincrono 202, conflito 409, conclusao e reload."""
    state_path = tmp_path / "pipeline_state.json"
    manifests_dir = tmp_path / "manifests"
    manifests_dir.mkdir()
    (manifests_dir / "processed_v1.0.0.json").write_text(
        json.dumps({"version": "1.0.0"}), encoding="utf-8"
    )

    monkeypatch.setattr(app_module, "PIPELINE_STATE_PATH", state_path)
    monkeypatch.setattr(app_module, "MANIFESTS_DIR", manifests_dir)

    started_event = threading.Event()
    release_event = threading.Event()
    reload_done_event = threading.Event()
    reload_calls: list[str] = []

    def fake_run_pipeline(
        dataset_version: str | None = None,
        seed: int = 42,
        skip_extract: bool = True,
        state_path: Path = state_path,
        raiz: Path = RAIZ,
        initial_state: dict[str, Any] | None = None,
        before_complete: Callable[[], Any] | None = None,
    ) -> dict[str, Any]:
        assert initial_state is not None
        started_event.set()
        assert release_event.wait(timeout=5.0), "Timeout aguardando liberacao do evento"
        state = dict(initial_state)
        state["stages"] = [
            {**stage, "status": "completed", "detail": "OK"}
            for stage in state["stages"]
        ]
        if before_complete is not None:
            before_complete()
        state["status"] = "completed"
        state["current_stage"] = None
        write_state_atomic(state, state_path)
        return state

    monkeypatch.setattr(app_module, "run_pipeline", fake_run_pipeline)

    application = create_app()
    original_reload = application.state.model_service.reload

    def tracked_reload():
        reload_calls.append("reloaded")
        result = original_reload()
        reload_done_event.set()
        return result

    monkeypatch.setattr(application.state.model_service, "reload", tracked_reload)

    client = TestClient(application)

    # 1) dataset_version invalida (path traversal) -> 422
    bad_res = client.post("/api/pipeline/run", json={"dataset_version": "../evil"})
    assert bad_res.status_code == 422

    # 2) Disparo valido -> 202 Accepted
    run_res = client.post(
        "/api/pipeline/run",
        json={"dataset_version": "1.1.0", "seed": 42, "skip_extract": True},
    )
    assert run_res.status_code == 202
    run_body = run_res.json()
    assert run_body["status"] == "running"
    assert run_body["dataset_version"] == "1.1.0"
    assert run_body["run_id"]

    assert started_event.wait(timeout=5.0), "Thread da pipeline nao iniciou a tempo"

    # 3) Segunda chamada concorrente enquanto running -> 409 Conflict
    conflict_res = client.post(
        "/api/pipeline/run",
        json={"dataset_version": "1.2.0", "seed": 42, "skip_extract": True},
    )
    assert conflict_res.status_code == 409

    # 4) Libera conclusao da pipeline e aguarda reload
    release_event.set()
    worker = application.state.pipeline_thread
    assert worker is not None
    worker.join(timeout=5.0)
    assert not worker.is_alive()
    assert reload_done_event.wait(timeout=5.0)
    assert len(reload_calls) == 1

    # 5) GET /api/pipeline/status reflete completed
    final_status = client.get("/api/pipeline/status")
    assert final_status.status_code == 200
    final_body = final_status.json()
    assert final_body["status"] == "completed"
    assert final_body["dataset_version"] == "1.1.0"
    assert all(stage["status"] == "completed" for stage in final_body["stages"])


def test_dashboard_tab_versions_present_and_no_http_literals():
    """Valida aba tab-versions, endpoints de pipeline/versoes e ausencia de URLs externas."""
    client = TestClient(create_app())
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]

    html = res.text
    assert "tab-versions" in html
    assert "/api/versions" in html
    assert "/api/pipeline/run" in html
    assert "/api/model/reload" in html
    assert "http://" not in html
    assert "https://" not in html


def test_pipeline_reloads_model_before_marking_completed(monkeypatch, tmp_path):
    """C1: run_pipeline executa before_complete antes de persistir status='completed' e trata falha."""
    monkeypatch.setattr(runner_module, "_run_subprocess", lambda cmd, cwd: None)

    fake_root = tmp_path / "repo"
    (fake_root / "data" / "raw").mkdir(parents=True)
    (fake_root / "data" / "raw" / "data.csv").write_text("col\n1\n", encoding="utf-8")

    # 1) Caminho de sucesso: durante before_complete(), status persistido ainda e 'running'
    state_ok_path = tmp_path / "state_ok.json"
    observed_status_during_reload: list[str] = []

    def ok_before_complete() -> None:
        persisted = read_pipeline_state(state_ok_path)
        observed_status_during_reload.append(persisted["status"])
        assert persisted["status"] == "running"
        assert all(
            stage["status"] in ("completed", "skipped")
            for stage in persisted["stages"]
        )

    final_ok = run_pipeline(
        dataset_version="1.3.0",
        seed=42,
        skip_extract=True,
        state_path=state_ok_path,
        raiz=fake_root,
        before_complete=ok_before_complete,
    )
    assert observed_status_during_reload == ["running"]
    assert final_ok["status"] == "completed"
    persisted_ok = read_pipeline_state(state_ok_path)
    assert persisted_ok["status"] == "completed"
    assert persisted_ok["current_stage"] is None
    assert persisted_ok["finished_at"] is not None

    # 2) Caminho de falha: se before_complete() falhar, status vai para 'failed' com '[reload]'
    state_fail_path = tmp_path / "state_fail.json"

    def failing_before_complete() -> None:
        raise RuntimeError("falha ao recarregar modelo")

    with pytest.raises(RuntimeError, match="falha ao recarregar modelo"):
        run_pipeline(
            dataset_version="1.4.0",
            seed=43,
            skip_extract=True,
            state_path=state_fail_path,
            raiz=fake_root,
            before_complete=failing_before_complete,
        )

    persisted_fail = read_pipeline_state(state_fail_path)
    assert persisted_fail["status"] == "failed"
    assert persisted_fail["finished_at"] is not None
    assert "[reload]" in (persisted_fail["error"] or "")
    assert "falha ao recarregar modelo" in (persisted_fail["error"] or "")


def test_dashboard_flowcharts_and_diff_banner():
    """C3: GET / inclui os 3 fluxogramas SVG inline, nos da pipeline, diff banner e no-store."""
    client = TestClient(create_app())
    res = client.get("/")
    assert res.status_code == 200
    assert "text/html" in res.headers["content-type"]

    html = res.text
    for expected_id in (
        "svg-arch-flow",
        "svg-docker-flow",
        "svg-pipeline-flow",
        "flow-node-extract",
        "flow-node-preprocess",
        "flow-node-experiments",
        "flow-node-train_champion",
        "flow-node-interpretability",
        "flow-node-reload",
        "pipeline-diff-banner",
    ):
        assert expected_id in html, f"Elemento esperado ausente no HTML: {expected_id}"

    assert 'cache: "no-store"' in html
    assert "http://" not in html
    assert "https://" not in html
