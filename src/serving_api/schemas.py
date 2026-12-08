"""Schemas Pydantic v2 estritos para inferencia e monitoramento da API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

REAL_STUDENT_EXAMPLE = {
    "marital_status": 2,
    "application_mode": 39,
    "application_order": 1,
    "course": 9773,
    "daytime_evening_attendance": 1,
    "previous_qualification": 19,
    "previous_qualification_grade": 133.1,
    "nationality": 1,
    "mothers_qualification": 19,
    "fathers_qualification": 19,
    "mothers_occupation": 9,
    "fathers_occupation": 4,
    "admission_grade": 131.0,
    "displaced": 0,
    "educational_special_needs": 0,
    "debtor": 1,
    "tuition_fees_up_to_date": 0,
    "gender": 1,
    "scholarship_holder": 0,
    "age_at_enrollment": 42,
    "international": 0,
    "cu_1st_credited": 0,
    "cu_1st_enrolled": 4,
    "cu_1st_evaluations": 5,
    "cu_1st_approved": 0,
    "cu_1st_grade": 0.0,
    "cu_1st_without_evaluations": 0,
    "unemployment_rate": 13.9,
    "inflation_rate": -0.3,
    "gdp": 0.79,
}


class StudentFeatures(BaseModel):
    """Vetor de entrada com as 30 features ordenadas de contracts/feature_schema.json."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"examples": [REAL_STUDENT_EXAMPLE]},
    )

    marital_status: int = Field(..., ge=0, description="Codigo do estado civil")
    application_mode: int = Field(..., ge=0, description="Codigo da modalidade de candidatura")
    application_order: int = Field(..., ge=0, description="Ordem de preferencia na candidatura")
    course: int = Field(..., ge=0, description="Codigo do curso")
    daytime_evening_attendance: int = Field(
        ..., ge=0, le=1, description="Turno (1=diurno, 0=noturno)"
    )
    previous_qualification: int = Field(
        ..., ge=0, description="Codigo da qualificacao previa"
    )
    previous_qualification_grade: float = Field(
        ..., ge=0.0, le=200.0, description="Nota da qualificacao previa (0 a 200)"
    )
    nationality: int = Field(..., ge=0, description="Codigo da nacionalidade")
    mothers_qualification: int = Field(..., ge=0, description="Escolaridade da mae")
    fathers_qualification: int = Field(..., ge=0, description="Escolaridade do pai")
    mothers_occupation: int = Field(..., ge=0, description="Ocupacao da mae")
    fathers_occupation: int = Field(..., ge=0, description="Ocupacao do pai")
    admission_grade: float = Field(
        ..., ge=0.0, le=200.0, description="Nota de admissao (0 a 200)"
    )
    displaced: int = Field(..., ge=0, le=1, description="Estudante deslocado (0/1)")
    educational_special_needs: int = Field(
        ..., ge=0, le=1, description="Necessidades educacionais especiais (0/1)"
    )
    debtor: int = Field(..., ge=0, le=1, description="Possui debito financeiro (0/1)")
    tuition_fees_up_to_date: int = Field(
        ..., ge=0, le=1, description="Mensalidades em dia (0/1)"
    )
    gender: int = Field(..., ge=0, le=1, description="Genero (0/1)")
    scholarship_holder: int = Field(..., ge=0, le=1, description="Bolsista (0/1)")
    age_at_enrollment: int = Field(
        ..., ge=15, le=100, description="Idade na matricula (15 a 100)"
    )
    international: int = Field(..., ge=0, le=1, description="Estudante internacional (0/1)")
    cu_1st_credited: int = Field(
        ..., ge=0, description="Unidades curriculares creditadas no 1o semestre"
    )
    cu_1st_enrolled: int = Field(
        ..., ge=0, description="Unidades curriculares matriculadas no 1o semestre"
    )
    cu_1st_evaluations: int = Field(
        ..., ge=0, description="Avaliacoes realizadas no 1o semestre"
    )
    cu_1st_approved: int = Field(
        ..., ge=0, description="Unidades curriculares aprovadas no 1o semestre"
    )
    cu_1st_grade: float = Field(
        ..., ge=0.0, le=20.0, description="Media das notas no 1o semestre (0 a 20)"
    )
    cu_1st_without_evaluations: int = Field(
        ..., ge=0, description="Unidades curriculares sem avaliacao no 1o semestre"
    )
    unemployment_rate: float = Field(..., ge=0.0, description="Taxa de desemprego (%)")
    inflation_rate: float = Field(..., description="Taxa de inflacao (%)")
    gdp: float = Field(..., description="Variacao do PIB (%)")


class PredictionResponse(BaseModel):
    """Resposta unitaria de predicao de risco de evasao."""

    prediction: Literal["Dropout", "Graduate"]
    target: Literal[0, 1]
    dropout_probability: float = Field(..., ge=0.0, le=1.0)
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    risk_level: Literal["baixo", "medio", "alto"]
    model_version: str
    mlflow_run_id: str


class BatchPredictRequest(BaseModel):
    """Requisicao de predicao em lote (1 a 500 estudantes)."""

    model_config = ConfigDict(extra="forbid")

    students: list[StudentFeatures] = Field(..., min_length=1, max_length=500)


class BatchPredictResponse(BaseModel):
    """Resposta de predicao em lote preservando a ordem da entrada."""

    count: int = Field(..., ge=1)
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Estado de saude e linhagem do modelo servido."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    model_version: str | None = None
    mlflow_run_id: str | None = None
    dataset_version: str | None = None
    decision_threshold: float | None = None
    registry_version: int | None = None
    trained_at: str | None = None
    detail: str | None = None


class PipelineRunRequest(BaseModel):
    """Parametros opcionais para execucao da pipeline ponta a ponta via API."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str | None = Field(
        default=None,
        pattern=r"^\d+\.\d+\.\d+$",
        description="Versao semver do dataset processed (ex: 1.1.0); omitir para auto-bump minor.",
    )
    seed: int = Field(
        default=42,
        ge=0,
        le=2_147_483_647,
        description="Seed aleatoria para split estratificado e modelos.",
    )
    skip_extract: bool = Field(
        default=True,
        description="Pula download raw se data/raw/data.csv ja existir.",
    )


class PipelineStageStatus(BaseModel):
    """Estado individual de uma etapa da pipeline MLOps."""

    name: str
    status: Literal["pending", "running", "completed", "failed", "skipped"]
    started_at: str | None = None
    finished_at: str | None = None
    duration_seconds: float | None = None
    detail: str | None = None


class PipelineStatusResponse(BaseModel):
    """Estado consolidado de execucao da pipeline MLOps."""

    run_id: str | None = None
    status: Literal["idle", "running", "completed", "failed"]
    dataset_version: str | None = None
    seed: int | None = None
    skip_extract: bool | None = None
    current_stage: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    stages: list[PipelineStageStatus] = Field(default_factory=list)


class DatasetManifestSummary(BaseModel):
    """Resumo de um manifesto de dataset (raw ou processed)."""

    layer: Literal["raw", "processed"]
    version: str
    filename: str
    created_at: str | None = None
    rows: int | None = None
    n_features: int | None = None
    seed: int | None = None
    sha256: str | None = None
    train_sha256: str | None = None
    val_rows: int | None = None
    test_rows: int | None = None


class ModelRegistryVersionSummary(BaseModel):
    """Resumo de uma versao registrada no MLflow Model Registry."""

    name: str
    version: int
    run_id: str | None = None
    stage: str | None = None
    status: str | None = None
    created_at: str | None = None
    model_family: str | None = None
    dataset_version: str | None = None
    decision_threshold: float | None = None
    val_f1: float | None = None
    test_f1: float | None = None
    is_serving: bool = False


class VersionsResponse(BaseModel):
    """Catalogo consolidado de versoes de datasets e modelos registrados."""

    datasets: list[DatasetManifestSummary] = Field(default_factory=list)
    raw_datasets: list[DatasetManifestSummary] = Field(default_factory=list)
    processed_datasets: list[DatasetManifestSummary] = Field(default_factory=list)
    active_dataset_version: str | None = None
    next_dataset_version: str
    registered_model_name: str
    serving_model_version: str | None = None
    serving_registry_version: int | None = None
    serving_run_id: str | None = None
    registry_versions: list[ModelRegistryVersionSummary] = Field(default_factory=list)
    mlflow_tracking_uri: str | None = None
    mlflow_ui_url: str | None = None
    mlflow_error: str | None = None
