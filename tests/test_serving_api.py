"""Testes unitarios e de integracao do modulo de servico FastAPI (Parte 4)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from src.serving_api.app import create_app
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
    expected_metadata = json.loads(
        (RAIZ / "artifacts" / "model_metadata.json").read_text(encoding="utf-8")
    )
    service = ModelService()
    assert service.loaded is True
    health = service.get_health()
    assert isinstance(health, HealthResponse)
    assert health.status == "ok"
    assert health.model_loaded is True
    assert health.model_version == expected_metadata["model_version"]
    assert health.decision_threshold == pytest.approx(expected_metadata["decision_threshold"])
    assert health.mlflow_run_id
    assert health.dataset_version == expected_metadata["dataset_version"]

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
    assert "uv run python -m src.modeling.train_champion" in health.detail

    dropout_dict, _ = _load_real_student_dicts()
    with pytest.raises(RuntimeError) as exc_info:
        service.predict_one(StudentFeatures(**dropout_dict))
    assert "uv run python -m src.modeling.train_champion" in str(exc_info.value)


def test_health_ok_with_loaded_model():
    """C1: GET /health retorna 200 ok com model_version, mlflow_run_id, dataset_version e threshold."""
    client = TestClient(create_app())
    resp = client.get("/health")
    assert resp.status_code == 200

    body = resp.json()
    metadata = json.loads((RAIZ / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_name"] == metadata["model_name"]
    assert body["model_version"] == metadata["model_version"]
    assert body["mlflow_run_id"] == metadata["mlflow_run_id"]
    assert body["dataset_version"] == metadata["dataset_version"]
    assert body["decision_threshold"] == pytest.approx(metadata["decision_threshold"])
    assert body["detail"] is None


def test_predict_high_and_low_risk_profiles():
    """C2: POST /predict retorna predicao e campos completos para perfis reais de alto e baixo risco."""
    client = TestClient(create_app())
    dropout_dict, graduate_dict = _load_real_student_dicts()
    metadata = json.loads((RAIZ / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))

    res_high = client.post("/predict", json=dropout_dict)
    assert res_high.status_code == 200
    high_body = res_high.json()
    assert high_body["prediction"] == "Dropout"
    assert high_body["target"] == 1
    assert 0.55 <= high_body["dropout_probability"] <= 1.0
    assert high_body["decision_threshold"] == pytest.approx(metadata["decision_threshold"])
    assert high_body["risk_level"] == "alto"
    assert high_body["model_version"] == metadata["model_version"]
    assert high_body["mlflow_run_id"] == metadata["mlflow_run_id"]

    res_low = client.post("/predict", json=graduate_dict)
    assert res_low.status_code == 200
    low_body = res_low.json()
    assert low_body["prediction"] == "Graduate"
    assert low_body["target"] == 0
    assert 0.0 <= low_body["dropout_probability"] < 0.35
    assert low_body["decision_threshold"] == pytest.approx(metadata["decision_threshold"])
    assert low_body["risk_level"] == "baixo"
    assert low_body["model_version"] == metadata["model_version"]
    assert low_body["mlflow_run_id"] == metadata["mlflow_run_id"]


def test_predict_batch_valid_and_empty_rejected():
    """C3: POST /predict/batch retorna count e predicoes ordenadas, e rejeita lista vazia com 422."""
    client = TestClient(create_app())
    dropout_dict, graduate_dict = _load_real_student_dicts()

    res = client.post("/predict/batch", json={"students": [dropout_dict, graduate_dict]})
    assert res.status_code == 200
    body = res.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["prediction"] == "Dropout"
    assert body["predictions"][0]["target"] == 1
    assert body["predictions"][1]["prediction"] == "Graduate"
    assert body["predictions"][1]["target"] == 0

    empty_res = client.post("/predict/batch", json={"students": []})
    assert empty_res.status_code == 422


def test_predict_strict_validation_422():
    """C4: POST /predict rejeita campo extra, binario invalido e nota negativa com HTTP 422."""
    client = TestClient(create_app())
    dropout_dict, _ = _load_real_student_dicts()

    # Campo extra desconhecido
    res_extra = client.post("/predict", json={**dropout_dict, "extra_field": 1})
    assert res_extra.status_code == 422

    # Campo binario com valor 2
    res_bin = client.post("/predict", json={**dropout_dict, "tuition_fees_up_to_date": 2})
    assert res_bin.status_code == 422

    # Nota negativa
    res_neg = client.post("/predict", json={**dropout_dict, "cu_1st_grade": -0.5})
    assert res_neg.status_code == 422


def test_degraded_mode_when_model_missing(tmp_path):
    """C5: ausencia de model.joblib coloca /health em degraded e retorna 503 em /predict e /predict/batch."""
    degraded_app = create_app(
        model_path=tmp_path / "missing.joblib",
        metadata_path=RAIZ / "artifacts" / "model_metadata.json",
    )
    client = TestClient(degraded_app)
    dropout_dict, _ = _load_real_student_dicts()

    health_res = client.get("/health")
    assert health_res.status_code == 200
    health_body = health_res.json()
    assert health_body["status"] == "degraded"
    assert health_body["model_loaded"] is False
    assert "uv run python -m src.modeling.train_champion" in health_body["detail"]

    pred_res = client.post("/predict", json=dropout_dict)
    assert pred_res.status_code == 503
    assert "uv run python -m src.modeling.train_champion" in pred_res.json()["detail"]

    batch_res = client.post("/predict/batch", json={"students": [dropout_dict]})
    assert batch_res.status_code == 503
    assert "uv run python -m src.modeling.train_champion" in batch_res.json()["detail"]


def test_predict_unseen_category_returns_200():
    """C6: categoria inedita (ex.: course=9999) retorna HTTP 200 sem excecao."""
    client = TestClient(create_app())
    _, graduate_dict = _load_real_student_dicts()
    unseen_payload = {**graduate_dict, "course": 9999}

    res = client.post("/predict", json=unseen_payload)
    assert res.status_code == 200
    body = res.json()
    assert body["prediction"] in ("Dropout", "Graduate")
    assert body["target"] in (0, 1)
    assert 0.0 <= body["dropout_probability"] <= 1.0


def test_root_fallback_and_docs_endpoints(monkeypatch, tmp_path):
    """T3: fallback HTML de GET / funciona mesmo se static/index.html nao existir."""
    import src.serving_api.app as app_module

    monkeypatch.setattr(app_module, "STATIC_INDEX", tmp_path / "missing_index.html")
    client = TestClient(create_app())

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers["content-type"]
    assert "/docs" in root_res.text

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200
    assert "text/html" in docs_res.headers["content-type"]


def test_demo_page_and_swagger_docs():
    """C8: GET / serve dashboard multi-abas autocontido, /docs e OpenAPI completo."""
    client = TestClient(create_app())

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert "text/html" in root_res.headers["content-type"]

    html = root_res.text
    assert "Alto Risco — Dropout" in html
    assert "Baixo Risco — Graduate" in html
    assert "/health" in html
    assert "/predict" in html
    assert "/predict/batch" in html
    assert "/api/overview" in html
    assert "/api/artifacts/shap_summary.png" in html
    assert "/docs" in html
    for tab_id in (
        "tab-overview",
        "tab-data",
        "tab-experiments",
        "tab-simulator",
    ):
        assert tab_id in html
    for field_name in (
        "cu_1st_approved",
        "cu_1st_grade",
        "tuition_fees_up_to_date",
        "cu_1st_enrolled",
        "scholarship_holder",
        "age_at_enrollment",
    ):
        assert field_name in html

    # Autocontido: zero dependencias externas / CDN
    assert "https://" not in html
    assert "http://" not in html

    docs_res = client.get("/docs")
    assert docs_res.status_code == 200
    assert "text/html" in docs_res.headers["content-type"]

    openapi_res = client.get("/openapi.json")
    assert openapi_res.status_code == 200
    paths = openapi_res.json()["paths"]
    assert "/health" in paths
    assert "/predict" in paths
    assert "/predict/batch" in paths
    assert "/api/overview" in paths
    assert "/api/artifacts/shap_summary.png" in paths


def test_api_overview_endpoint():
    """GET /api/overview consolida manifestos, experimentos, metadados, SHAP e health."""
    client = TestClient(create_app())
    resp = client.get("/api/overview")
    assert resp.status_code == 200

    body = resp.json()
    assert body["raw_manifest"]["linhas"] == 4424
    assert body["raw_manifest"]["colunas"] == 37
    assert body["processed_manifest"]["counts"]["filtered_rows"] == 3630
    assert body["processed_manifest"]["n_features"] == 30

    assert body["experiments"]["champion_model"] == "lightgbm"
    assert len(body["experiments"]["ranking"]) == 4

    assert body["model_metadata"]["model_name"] == "lightgbm"
    assert body["model_metadata"]["decision_threshold"] == pytest.approx(0.55)

    cm = body["error_summary"]["confusion_matrix"]
    assert cm["tp"] == 184
    assert cm["fp"] == 26
    assert cm["tn"] == 306
    assert cm["fn"] == 29
    assert cm["total"] == 545

    top_shap = body["error_summary"]["top_shap"]
    assert len(top_shap) == 10
    assert top_shap[0]["feature"] == "cu_1st_approved"
    assert top_shap[1]["feature"] == "tuition_fees_up_to_date"

    assert body["shap_image_available"] is True
    assert body["health"]["status"] == "ok"


def test_shap_summary_artifact_endpoint():
    """GET /api/artifacts/shap_summary.png retorna PNG valido com content-type image/png."""
    client = TestClient(create_app())
    resp = client.get("/api/artifacts/shap_summary.png")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "image/png"
    assert resp.content.startswith(b"\x89PNG\r\n\x1a\n")


def test_api_overview_and_shap_missing_artifacts(monkeypatch, tmp_path):
    """Artefatos opcionais ausentes retornam null em /api/overview e 404 orientativo no SHAP."""
    import src.serving_api.app as app_module

    monkeypatch.setattr(app_module, "RAW_MANIFEST_PATH", tmp_path / "raw.json")
    monkeypatch.setattr(app_module, "PROCESSED_MANIFEST_PATH", tmp_path / "proc.json")
    monkeypatch.setattr(app_module, "EXPERIMENT_REPORT_PATH", tmp_path / "exp.json")
    monkeypatch.setattr(app_module, "ERROR_ANALYSIS_PATH", tmp_path / "error.md")
    monkeypatch.setattr(app_module, "SHAP_SUMMARY_PATH", tmp_path / "shap.png")

    client = TestClient(create_app())
    overview_res = client.get("/api/overview")
    assert overview_res.status_code == 200
    body = overview_res.json()
    assert body["raw_manifest"] is None
    assert body["processed_manifest"] is None
    assert body["experiments"] is None
    assert body["error_summary"] is None
    assert body["shap_image_available"] is False
    assert body["health"]["status"] == "ok"

    shap_res = client.get("/api/artifacts/shap_summary.png")
    assert shap_res.status_code == 404
    assert "uv run python -m src.modeling.interpretability" in shap_res.json()["detail"]



