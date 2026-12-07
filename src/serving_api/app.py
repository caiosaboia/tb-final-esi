"""Aplicacao FastAPI para predicao de evasao academica (Parte 4)."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse, Response

from src.serving_api.model_service import TRAIN_HINT, ModelService
from src.serving_api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)

STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"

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

    return application


app = create_app()
