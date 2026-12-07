"""Testes unitarios e de integracao do modulo de servico FastAPI (Parte 4)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from src.serving_api.model_service import ModelService, build_prediction, classify_risk
from src.serving_api.schemas import (
    BatchPredictRequest,
    HealthResponse,
    PredictionResponse,
    StudentFeatures,
)

RAIZ = Path(__file__).resolve().parents[1]
SCHEMA_PATH = RAIZ / "contracts" / "feature_schema.json"
TEST_PARQUET = RAIZ / "data" / "processed" / "test.parquet"


def _load_real_student_dicts() -> tuple[dict, dict]:
    """Carrega dois perfis reais do split test: um Dropout e um Graduate."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    cols = [f["name"] for f in schema["features"]]
    df = pd.read_parquet(TEST_PARQUET)

    dropout_row = df[df["target"] == 1].sort_values(
        ["tuition_fees_up_to_date", "cu_1st_approved", "cu_1st_grade"],
        ascending=[True, True, True],
    ).iloc[0]
    graduate_row = df[df["target"] == 0].sort_values(
        ["tuition_fees_up_to_date", "cu_1st_approved", "cu_1st_grade"],
        ascending=[False, False, False],
    ).iloc[0]

    def _to_native(row: pd.Series) -> dict:
        payload = {}
        for feat in schema["features"]:
            name = feat["name"]
            payload[name] = int(row[name]) if feat["dtype"] == "int64" else float(row[name])
        return payload

    assert len(cols) == 30
    return _to_native(dropout_row), _to_native(graduate_row)


def test_student_features_schema_order_and_strict_bounds():
    """T2: StudentFeatures espelha as 30 features do contrato e rejeita extras/bounds invalidos."""
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    expected_fields = [f["name"] for f in schema["features"]]
    assert list(StudentFeatures.model_fields.keys()) == expected_fields
    assert len(StudentFeatures.model_fields) == 30

    dropout_dict, graduate_dict = _load_real_student_dicts()
    assert StudentFeatures(**dropout_dict).course == dropout_dict["course"]
    assert StudentFeatures(**graduate_dict).age_at_enrollment == graduate_dict["age_at_enrollment"]

    # Campo extra proibido
    with pytest.raises(ValidationError):
        StudentFeatures(**{**dropout_dict, "cu_2nd_grade": 12.0})

    # Binario fora de [0, 1]
    with pytest.raises(ValidationError):
        StudentFeatures(**{**dropout_dict, "debtor": 2})

    # Nota negativa e nota acima de 20
    with pytest.raises(ValidationError):
        StudentFeatures(**{**dropout_dict, "cu_1st_grade": -1.0})
    with pytest.raises(ValidationError):
        StudentFeatures(**{**dropout_dict, "cu_1st_grade": 20.5})

    # Idade fora de [15, 100]
    with pytest.raises(ValidationError):
        StudentFeatures(**{**dropout_dict, "age_at_enrollment": 14})

    # Batch vazio rejeitado
    with pytest.raises(ValidationError):
        BatchPredictRequest(students=[])


def test_risk_level_boundaries():
    """C7: fronteiras de risk_level e classificacao exata no decision_threshold (0.55)."""
    threshold = 0.55
    assert classify_risk(0.34, threshold) == "baixo"
    assert classify_risk(0.35, threshold) == "medio"
    assert classify_risk(0.54, threshold) == "medio"
    assert classify_risk(0.55, threshold) == "alto"
    assert classify_risk(0.99, threshold) == "alto"

    pred_low = build_prediction(0.34, threshold, "1.0.0", "run-test")
    assert pred_low.target == 0
    assert pred_low.prediction == "Graduate"
    assert pred_low.risk_level == "baixo"

    pred_mid = build_prediction(0.35, threshold, "1.0.0", "run-test")
    assert pred_mid.target == 0
    assert pred_mid.prediction == "Graduate"
    assert pred_mid.risk_level == "medio"

    pred_below = build_prediction(0.54, threshold, "1.0.0", "run-test")
    assert pred_below.target == 0
    assert pred_below.prediction == "Graduate"
    assert pred_below.risk_level == "medio"

    pred_edge = build_prediction(0.55, threshold, "1.0.0", "run-test")
    assert pred_edge.target == 1
    assert pred_edge.prediction == "Dropout"
    assert pred_edge.risk_level == "alto"


def test_model_service_loaded_predictions():
    """T2: ModelService carrega model.joblib + model_metadata.json e prediz unitario e lote."""
    service = ModelService()
    assert service.loaded is True
    health = service.get_health()
    assert isinstance(health, HealthResponse)
    assert health.status == "ok"
    assert health.model_loaded is True
    assert health.model_version == "1.0.0"
    assert health.decision_threshold == pytest.approx(0.55)
    assert health.mlflow_run_id
    assert health.dataset_version == "1.0.0"

    dropout_dict, graduate_dict = _load_real_student_dicts()
    pred_high = service.predict_one(StudentFeatures(**dropout_dict))
    pred_low = service.predict_one(StudentFeatures(**graduate_dict))

    assert isinstance(pred_high, PredictionResponse)
    assert pred_high.prediction == "Dropout"
    assert pred_high.target == 1
    assert pred_high.risk_level == "alto"
    assert 0.55 <= pred_high.dropout_probability <= 1.0

    assert pred_low.prediction == "Graduate"
    assert pred_low.target == 0
    assert pred_low.risk_level == "baixo"
    assert 0.0 <= pred_low.dropout_probability < 0.35

    batch = service.predict_batch(
        [StudentFeatures(**dropout_dict), StudentFeatures(**graduate_dict)]
    )
    assert len(batch) == 2
    assert batch[0] == pred_high
    assert batch[1] == pred_low


def test_model_service_degraded_when_artifacts_missing(tmp_path):
    """T2: ModelService entra em modo degradado sem derrubar startup quando falta model.joblib."""
    service = ModelService(
        model_path=tmp_path / "missing_model.joblib",
        metadata_path=RAIZ / "artifacts" / "model_metadata.json",
    )
    assert service.loaded is False
    health = service.get_health()
    assert health.status == "degraded"
    assert health.model_loaded is False
    assert health.detail is not None
    assert "python -m src.modeling.train_champion" in health.detail

    dropout_dict, _ = _load_real_student_dicts()
    with pytest.raises(RuntimeError) as exc_info:
        service.predict_one(StudentFeatures(**dropout_dict))
    assert "python -m src.modeling.train_champion" in str(exc_info.value)
