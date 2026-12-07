"""Servico de carga do modelo campeao e execucao de inferencia."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd

from src.serving_api.schemas import (
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)

RAIZ = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = RAIZ / "artifacts" / "model.joblib"
DEFAULT_METADATA_PATH = RAIZ / "artifacts" / "model_metadata.json"
TRAIN_HINT = "uv run python -m src.modeling.train_champion"
LOW_RISK_CUTOFF = 0.35


def classify_risk(
    probability: float, threshold: float
) -> Literal["baixo", "medio", "alto"]:
    """Classifica o nivel de risco com base na probabilidade e limiar de decisao."""
    if probability >= threshold:
        return "alto"
    if probability < LOW_RISK_CUTOFF:
        return "baixo"
    return "medio"


def build_prediction(
    probability: float,
    threshold: float,
    model_version: str,
    mlflow_run_id: str,
) -> PredictionResponse:
    """Converte probabilidade de evasao em PredictionResponse aplicando o limiar."""
    prob = float(probability)
    target: Literal[0, 1] = 1 if prob >= threshold else 0
    prediction: Literal["Dropout", "Graduate"] = "Dropout" if target == 1 else "Graduate"
    return PredictionResponse(
        prediction=prediction,
        target=target,
        dropout_probability=prob,
        decision_threshold=float(threshold),
        risk_level=classify_risk(prob, threshold),
        model_version=model_version,
        mlflow_run_id=mlflow_run_id,
    )


def _resolve_path(explicit: str | Path | None, env_var: str, default: Path) -> Path:
    if explicit is not None:
        return Path(explicit)
    env_value = os.getenv(env_var)
    if env_value:
        return Path(env_value)
    return default


class ModelService:
    """Encapsula carga do Pipeline joblib, metadados e predicao unitaria/lote."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
    ) -> None:
        self.model_path = _resolve_path(model_path, "MODEL_PATH", DEFAULT_MODEL_PATH)
        self.metadata_path = _resolve_path(
            metadata_path, "METADATA_PATH", DEFAULT_METADATA_PATH
        )
        self.loaded: bool = False
        self.pipeline = None
        self.metadata: dict | None = None
        self.detail: str | None = None
        self._load()

    def _load(self) -> None:
        missing = [
            str(p) for p in (self.model_path, self.metadata_path) if not p.exists()
        ]
        if missing:
            self.loaded = False
            self.detail = (
                f"Artefato(s) ausente(s): {', '.join(missing)}. "
                f"Execute `{TRAIN_HINT}` para gerar o modelo campeao."
            )
            return

        try:
            metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            pipeline = joblib.load(self.model_path)
            required_keys = (
                "model_name",
                "model_version",
                "mlflow_run_id",
                "dataset_version",
                "decision_threshold",
                "features",
            )
            absent = [k for k in required_keys if k not in metadata]
            if absent:
                raise ValueError(f"Chaves ausentes em model_metadata.json: {absent}")
        except Exception as exc:  # pragma: no cover - falha inesperada de leitura
            self.loaded = False
            self.pipeline = None
            self.metadata = None
            self.detail = (
                f"Falha ao carregar modelo/metadados ({exc}). "
                f"Execute `{TRAIN_HINT}` para regenerar os artefatos."
            )
            return

        self.metadata = metadata
        self.pipeline = pipeline
        self.loaded = True
        self.detail = None

    def get_health(self) -> HealthResponse:
        """Retorna estado de saude da API e linhagem do modelo quando carregado."""
        if not self.loaded or self.metadata is None:
            return HealthResponse(
                status="degraded",
                model_loaded=False,
                detail=self.detail,
            )
        return HealthResponse(
            status="ok",
            model_loaded=True,
            model_name=str(self.metadata["model_name"]),
            model_version=str(self.metadata["model_version"]),
            mlflow_run_id=str(self.metadata["mlflow_run_id"]),
            dataset_version=str(self.metadata["dataset_version"]),
            decision_threshold=float(self.metadata["decision_threshold"]),
            detail=None,
        )

    def predict_batch(self, students: list[StudentFeatures]) -> list[PredictionResponse]:
        """Executa inferencia em lote preservando a ordem exata das colunas de treino."""
        if not self.loaded or self.pipeline is None or self.metadata is None:
            raise RuntimeError(
                self.detail
                or f"Modelo nao carregado. Execute `{TRAIN_HINT}` para gerar o modelo."
            )

        feature_order: list[str] = list(self.metadata["features"])
        rows = [student.model_dump() for student in students]
        df = pd.DataFrame(rows, columns=feature_order)

        probabilities = self.pipeline.predict_proba(df)[:, 1]
        threshold = float(self.metadata["decision_threshold"])
        model_version = str(self.metadata["model_version"])
        mlflow_run_id = str(self.metadata["mlflow_run_id"])

        return [
            build_prediction(
                probability=float(prob),
                threshold=threshold,
                model_version=model_version,
                mlflow_run_id=mlflow_run_id,
            )
            for prob in probabilities
        ]

    def predict_one(self, student: StudentFeatures) -> PredictionResponse:
        """Executa inferencia para um unico estudante."""
        return self.predict_batch([student])[0]
