"""Aplicacao FastAPI para predicao de evasao academica (Parte 4)."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import threading
from typing import Any

from fastapi import Body, FastAPI, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse, Response
from mlflow.tracking import MlflowClient

from src.modeling.common import (
    MANIFESTS_DIR as DEFAULT_MANIFESTS_DIR,
    PROCESSED_MANIFEST_RE,
    RAW_MANIFEST_RE,
    proxima_versao_minor,
    resolver_manifesto_processed_mais_recente,
)
from src.modeling.experiments import get_tracking_uri
from src.modeling.train_champion import REGISTERED_MODEL_NAME
from src.pipeline.runner import (
    PIPELINE_STATE_PATH as DEFAULT_PIPELINE_STATE_PATH,
    build_initial_running_state,
    read_pipeline_state,
    run_pipeline,
    write_state_atomic,
)
from src.serving_api.model_service import RAIZ, TRAIN_HINT, ModelService
from src.serving_api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    DatasetManifestSummary,
    HealthResponse,
    ModelRegistryVersionSummary,
    PipelineRunRequest,
    PipelineStatusResponse,
    PredictionResponse,
    StudentFeatures,
    VersionsResponse,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
MANIFESTS_DIR = DEFAULT_MANIFESTS_DIR
RAW_MANIFEST_PATH = RAIZ / "data" / "manifests" / "raw_v1.0.0.json"
DEFAULT_PROCESSED_MANIFEST_PATH = RAIZ / "data" / "manifests" / "processed_v1.0.0.json"
PROCESSED_MANIFEST_PATH = DEFAULT_PROCESSED_MANIFEST_PATH
EXPERIMENT_REPORT_PATH = RAIZ / "artifacts" / "experiment_report.json"
MODEL_METADATA_PATH = RAIZ / "artifacts" / "model_metadata.json"
ERROR_ANALYSIS_PATH = RAIZ / "artifacts" / "error_analysis.md"
SHAP_SUMMARY_PATH = RAIZ / "artifacts" / "shap_summary.png"
PIPELINE_STATE_PATH = DEFAULT_PIPELINE_STATE_PATH
INTERPRETABILITY_HINT = "uv run python -m src.modeling.interpretability"

_SHAP_ROW_RE = re.compile(
    r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|\s*`([^`]+)`\s*\|\s*(.+?)\s*\|$"
)


def _load_optional_json(path: Path) -> dict[str, Any] | None:
    """Le um artefato JSON opcional retornando None se ausente ou invalido."""
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def _parse_error_summary(path: Path) -> dict[str, Any] | None:
    """Extrai matriz de confusao (TP/FP/TN/FN) e top 10 SHAP de error_analysis.md."""
    if not path.is_file():
        return None
    try:
        content = path.read_text(encoding="utf-8")
    except OSError:
        return None

    confusion: dict[str, int] = {}
    for key in ("tp", "fp", "tn", "fn"):
        match = re.search(rf"\*\*{key.upper()}\b[^`]*`(\d+)`", content)
        if match:
            confusion[key] = int(match.group(1))
    if len(confusion) == 4:
        confusion["total"] = sum(confusion.values())

    top_shap: list[dict[str, Any]] = []
    for raw_line in content.splitlines():
        row_match = _SHAP_ROW_RE.match(raw_line.strip())
        if not row_match:
            continue
        try:
            top_shap.append(
                {
                    "rank": int(row_match.group(1)),
                    "feature": row_match.group(2),
                    "mean_abs_shap": float(row_match.group(3)),
                    "mean_shap": float(row_match.group(4)),
                    "corr_value_shap": float(row_match.group(5)),
                    "direction": row_match.group(6),
                }
            )
        except ValueError:
            continue
        if len(top_shap) >= 10:
            break

    if not confusion and not top_shap:
        return None

    return {
        "confusion_matrix": confusion or None,
        "top_shap": top_shap,
    }


def _file_mtime_utc(path: Path) -> str:
    return datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc).isoformat()


def _parse_semver_tuple(name: str, pattern: re.Pattern[str]) -> tuple[int, int, int] | None:
    match = pattern.match(name)
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _collect_dataset_manifests(
    manifests_dir: Path,
) -> tuple[list[DatasetManifestSummary], list[DatasetManifestSummary]]:
    """Lista manifestos raw e processed ordenados do mais recente para o mais antigo."""
    manifests_path = Path(manifests_dir)
    if not manifests_path.is_dir():
        return [], []

    raw_items: list[tuple[tuple[int, int, int], DatasetManifestSummary]] = []
    proc_items: list[tuple[tuple[int, int, int], DatasetManifestSummary]] = []

    for entry in manifests_path.iterdir():
        if not entry.is_file():
            continue

        raw_ver = _parse_semver_tuple(entry.name, RAW_MANIFEST_RE)
        if raw_ver is not None:
            data = _load_optional_json(entry)
            if data is None:
                continue
            ver_str = str(data.get("versao") or f"{raw_ver[0]}.{raw_ver[1]}.{raw_ver[2]}").lstrip("v")
            raw_items.append(
                (
                    raw_ver,
                    DatasetManifestSummary(
                        layer="raw",
                        version=ver_str,
                        filename=entry.name,
                        created_at=data.get("created_at")
                        or data.get("data_coleta")
                        or _file_mtime_utc(entry),
                        rows=data.get("linhas"),
                        n_features=data.get("colunas"),
                        sha256=data.get("sha256"),
                    ),
                )
            )
            continue

        proc_ver = _parse_semver_tuple(entry.name, PROCESSED_MANIFEST_RE)
        if proc_ver is not None:
            data = _load_optional_json(entry)
            if data is None:
                continue
            ver_str = str(data.get("version") or f"{proc_ver[0]}.{proc_ver[1]}.{proc_ver[2]}").lstrip("v")
            counts = data.get("counts") if isinstance(data.get("counts"), dict) else {}
            splits = data.get("splits") if isinstance(data.get("splits"), dict) else {}
            train_info = splits.get("train") if isinstance(splits.get("train"), dict) else {}
            val_info = splits.get("val") if isinstance(splits.get("val"), dict) else {}
            test_info = splits.get("test") if isinstance(splits.get("test"), dict) else {}
            proc_items.append(
                (
                    proc_ver,
                    DatasetManifestSummary(
                        layer="processed",
                        version=ver_str,
                        filename=entry.name,
                        created_at=data.get("created_at") or _file_mtime_utc(entry),
                        rows=counts.get("deduplicated_rows"),
                        n_features=data.get("n_features"),
                        seed=data.get("seed"),
                        sha256=train_info.get("sha256"),
                        train_sha256=train_info.get("sha256"),
                        val_rows=val_info.get("rows"),
                        test_rows=test_info.get("rows"),
                    ),
                )
            )

    raw_items.sort(key=lambda item: item[0], reverse=True)
    proc_items.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in raw_items], [item[1] for item in proc_items]


def _collect_mlflow_registry_versions(
    health: HealthResponse,
) -> tuple[str, list[ModelRegistryVersionSummary], str | None]:
    """Consulta versoes do modelo no MLflow Registry com degradacao graciosa."""
    tracking_uri = get_tracking_uri(RAIZ)
    if tracking_uri.startswith("sqlite:///"):
        sqlite_path = Path(tracking_uri.removeprefix("sqlite:///"))
        if not sqlite_path.exists():
            return tracking_uri, [], "Banco SQLite do MLflow ainda nao inicializado."

    try:
        client = MlflowClient(tracking_uri=tracking_uri)
        raw_versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
        sorted_versions = sorted(
            raw_versions,
            key=lambda mv: int(mv.version),
            reverse=True,
        )
        summaries: list[ModelRegistryVersionSummary] = []
        for mv in sorted_versions:
            version_num = int(mv.version)
            run_id = mv.run_id
            model_family: str | None = None
            dataset_version: str | None = None
            decision_threshold: float | None = None
            val_f1: float | None = None
            test_f1: float | None = None

            if run_id:
                try:
                    run = client.get_run(run_id)
                    tags = run.data.tags or {}
                    params = run.data.params or {}
                    metrics = run.data.metrics or {}
                    model_family = tags.get("model_family") or params.get("model_family")
                    dataset_version = tags.get("dataset_version")
                    if "decision_threshold" in params:
                        decision_threshold = float(params["decision_threshold"])
                    if "val_f1" in metrics:
                        val_f1 = float(metrics["val_f1"])
                    if "test_f1" in metrics:
                        test_f1 = float(metrics["test_f1"])
                except Exception:
                    pass

            created_at: str | None = None
            if getattr(mv, "creation_timestamp", None):
                created_at = datetime.fromtimestamp(
                    float(mv.creation_timestamp) / 1000.0,
                    tz=timezone.utc,
                ).isoformat()

            is_serving = bool(
                health.model_loaded
                and (
                    (health.registry_version is not None and health.registry_version == version_num)
                    or (health.mlflow_run_id is not None and run_id == health.mlflow_run_id)
                )
            )

            summaries.append(
                ModelRegistryVersionSummary(
                    name=str(mv.name),
                    version=version_num,
                    run_id=run_id,
                    stage=getattr(mv, "current_stage", None),
                    status=getattr(mv, "status", None),
                    created_at=created_at,
                    model_family=model_family,
                    dataset_version=dataset_version,
                    decision_threshold=decision_threshold,
                    val_f1=val_f1,
                    test_f1=test_f1,
                    is_serving=is_serving,
                )
            )
        return tracking_uri, summaries, None
    except Exception as exc:
        return tracking_uri, [], str(exc)

_FALLBACK_HTML = """<!DOCTYPE html>
<html lang="pt-BR">
<head><meta charset="utf-8"><title>API Predicao de Evasao Academica</title></head>
<body>
  <h1>API de Predicao de Evasao Academica (UCI 697)</h1>
  <p>Consulte a documentacao interativa em <a href="/docs">/docs</a> ou o status em <a href="/health">/health</a>.</p>
</body>
</html>
"""


def create_app(
    model_path: str | Path | None = None,
    metadata_path: str | Path | None = None,
) -> FastAPI:
    """Constroi a instancia FastAPI com endpoints de saude e inferencia."""
    service = ModelService(model_path=model_path, metadata_path=metadata_path)
    api_version = (
        str(service.metadata["model_version"])
        if service.loaded and service.metadata is not None
        else "1.0.0"
    )

    application = FastAPI(
        title="API de Predicao de Evasao Academica (UCI 697)",
        description=(
            "Modulo 3 — Servico REST de inferencia para predicao de risco de evasao "
            "academica apos o 1o semestre usando o modelo campeao registrado no MLflow."
        ),
        version=api_version,
    )
    application.state.model_service = service
    application.state.pipeline_lock = threading.Lock()
    application.state.pipeline_thread = None

    def _require_loaded_service() -> ModelService:
        health_snapshot = service.get_health()
        if not health_snapshot.model_loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=health_snapshot.detail
                or f"Modelo nao carregado. Execute `{TRAIN_HINT}`.",
            )
        return service

    @application.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root() -> Response:
        if STATIC_INDEX.exists():
            return FileResponse(STATIC_INDEX, media_type="text/html")
        return HTMLResponse(content=_FALLBACK_HTML, status_code=status.HTTP_200_OK)

    @application.get("/health", response_model=HealthResponse, tags=["Monitoramento"])
    def health() -> HealthResponse:
        return service.get_health()

    @application.post("/predict", response_model=PredictionResponse, tags=["Inferencia"])
    def predict(student: StudentFeatures) -> PredictionResponse:
        loaded_service = _require_loaded_service()
        try:
            return loaded_service.predict_one(student)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.post(
        "/predict/batch", response_model=BatchPredictResponse, tags=["Inferencia"]
    )
    def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
        loaded_service = _require_loaded_service()
        try:
            predictions = loaded_service.predict_batch(payload.students)
        except RuntimeError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc
        return BatchPredictResponse(count=len(predictions), predictions=predictions)

    @application.get("/api/overview", tags=["Demonstracao"])
    def get_overview() -> dict[str, Any]:
        """Consolida manifestos, experimentos, metadados, resumo SHAP/erros e saude."""
        processed_manifest_path = (
            resolver_manifesto_processed_mais_recente(MANIFESTS_DIR)
            if PROCESSED_MANIFEST_PATH == DEFAULT_PROCESSED_MANIFEST_PATH
            else PROCESSED_MANIFEST_PATH
        )
        metadata_snapshot = service.get_metadata_snapshot()
        return {
            "raw_manifest": _load_optional_json(RAW_MANIFEST_PATH),
            "processed_manifest": _load_optional_json(processed_manifest_path),
            "experiments": _load_optional_json(EXPERIMENT_REPORT_PATH),
            "model_metadata": (
                metadata_snapshot
                if metadata_snapshot is not None
                else _load_optional_json(MODEL_METADATA_PATH)
            ),
            "error_summary": _parse_error_summary(ERROR_ANALYSIS_PATH),
            "shap_image_available": SHAP_SUMMARY_PATH.is_file(),
            "health": service.get_health().model_dump(),
        }

    @application.get("/api/artifacts/shap_summary.png", tags=["Demonstracao"])
    def get_shap_summary_artifact() -> Response:
        """Serve o grafico SHAP global gerado na etapa de interpretabilidade."""
        if not SHAP_SUMMARY_PATH.is_file():
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=(
                    "Artefato artifacts/shap_summary.png nao encontrado. "
                    f"Execute `{INTERPRETABILITY_HINT}` para gerar o grafico SHAP."
                ),
            )
        return FileResponse(SHAP_SUMMARY_PATH, media_type="image/png")

    @application.get(
        "/api/versions",
        response_model=VersionsResponse,
        tags=["Pipeline & Versoes"],
    )
    def get_versions() -> VersionsResponse:
        """Lista historico de datasets (raw/processed) e versoes no MLflow Registry."""
        raw_datasets, processed_datasets = _collect_dataset_manifests(MANIFESTS_DIR)
        health_snapshot = service.get_health()
        tracking_uri, registry_versions, mlflow_error = _collect_mlflow_registry_versions(
            health_snapshot
        )
        mlflow_ui_url = os.getenv("MLFLOW_UI_URL", "").strip() or None
        return VersionsResponse(
            datasets=[*processed_datasets, *raw_datasets],
            raw_datasets=raw_datasets,
            processed_datasets=processed_datasets,
            active_dataset_version=(
                processed_datasets[0].version if processed_datasets else None
            ),
            next_dataset_version=proxima_versao_minor(MANIFESTS_DIR),
            registered_model_name=REGISTERED_MODEL_NAME,
            serving_model_version=health_snapshot.model_version,
            serving_registry_version=health_snapshot.registry_version,
            serving_run_id=health_snapshot.mlflow_run_id,
            registry_versions=registry_versions,
            mlflow_tracking_uri=tracking_uri,
            mlflow_ui_url=mlflow_ui_url,
            mlflow_error=mlflow_error,
        )

    @application.get(
        "/api/pipeline/status",
        response_model=PipelineStatusResponse,
        tags=["Pipeline & Versoes"],
    )
    def get_pipeline_status() -> PipelineStatusResponse:
        """Retorna o estado atual ou idle da execucao da pipeline MLOps."""
        state = read_pipeline_state(PIPELINE_STATE_PATH)
        return PipelineStatusResponse(**state)

    @application.post(
        "/api/pipeline/run",
        response_model=PipelineStatusResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["Pipeline & Versoes"],
    )
    def trigger_pipeline_run(
        payload: PipelineRunRequest | None = Body(default=None),
    ) -> PipelineStatusResponse:
        """Dispara execucao assincrona da pipeline completa e recarrega o modelo ao fim."""
        req = payload or PipelineRunRequest()
        state_path = PIPELINE_STATE_PATH
        manifests_dir = MANIFESTS_DIR

        with application.state.pipeline_lock:
            current_thread: threading.Thread | None = application.state.pipeline_thread
            if current_thread is not None and current_thread.is_alive():
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Pipeline ja esta em execucao.",
                )
            persisted = read_pipeline_state(state_path)
            if persisted.get("status") == "running":
                raise HTTPException(
                    status_code=status.HTTP_409_CONFLICT,
                    detail="Pipeline ja esta em execucao.",
                )

            target_version = req.dataset_version or proxima_versao_minor(manifests_dir)
            initial_state = build_initial_running_state(
                dataset_version=target_version,
                seed=req.seed,
                skip_extract=req.skip_extract,
            )
            write_state_atomic(initial_state, state_path)

            def _execute_in_background() -> None:
                try:
                    run_pipeline(
                        dataset_version=target_version,
                        seed=req.seed,
                        skip_extract=req.skip_extract,
                        state_path=state_path,
                        raiz=RAIZ,
                        initial_state=initial_state,
                        before_complete=service.reload,
                    )
                except Exception:
                    # O estado 'failed' ja foi persistido em pipeline_state.json pelo runner.
                    try:
                        service.reload()
                    except Exception:
                        pass

            worker = threading.Thread(
                target=_execute_in_background,
                name=f"pipeline-{initial_state['run_id']}",
                daemon=True,
            )
            application.state.pipeline_thread = worker
            worker.start()

        return PipelineStatusResponse(**initial_state)

    @application.post(
        "/api/model/reload",
        response_model=HealthResponse,
        tags=["Pipeline & Versoes"],
    )
    def reload_model() -> HealthResponse:
        """Recarrega model.joblib e model_metadata.json em memoria sem reiniciar a API."""
        return service.reload()

    return application


app = create_app()
