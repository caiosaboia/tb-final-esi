"""Aplicacao FastAPI para predicao de evasao academica (Parte 4)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse, Response

from src.serving_api.model_service import RAIZ, TRAIN_HINT, ModelService
from src.serving_api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"
RAW_MANIFEST_PATH = RAIZ / "data" / "manifests" / "raw_v1.0.0.json"
PROCESSED_MANIFEST_PATH = RAIZ / "data" / "manifests" / "processed_v1.0.0.json"
EXPERIMENT_REPORT_PATH = RAIZ / "artifacts" / "experiment_report.json"
MODEL_METADATA_PATH = RAIZ / "artifacts" / "model_metadata.json"
ERROR_ANALYSIS_PATH = RAIZ / "artifacts" / "error_analysis.md"
SHAP_SUMMARY_PATH = RAIZ / "artifacts" / "shap_summary.png"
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

    def _require_loaded_service() -> ModelService:
        if not service.loaded:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=service.detail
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
        return loaded_service.predict_one(student)

    @application.post(
        "/predict/batch", response_model=BatchPredictResponse, tags=["Inferencia"]
    )
    def predict_batch(payload: BatchPredictRequest) -> BatchPredictResponse:
        loaded_service = _require_loaded_service()
        predictions = loaded_service.predict_batch(payload.students)
        return BatchPredictResponse(count=len(predictions), predictions=predictions)

    @application.get("/api/overview", tags=["Demonstracao"])
    def get_overview() -> dict[str, Any]:
        """Consolida manifestos, experimentos, metadados, resumo SHAP/erros e saude."""
        return {
            "raw_manifest": _load_optional_json(RAW_MANIFEST_PATH),
            "processed_manifest": _load_optional_json(PROCESSED_MANIFEST_PATH),
            "experiments": _load_optional_json(EXPERIMENT_REPORT_PATH),
            "model_metadata": (
                service.metadata
                if service.metadata is not None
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

    return application


app = create_app()
