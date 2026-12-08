"""Orquestrador ponta a ponta da pipeline MLOps (extract -> interpretability)."""

from src.pipeline.runner import (
    PIPELINE_STAGES,
    PIPELINE_STATE_PATH,
    build_idle_state,
    build_initial_running_state,
    read_pipeline_state,
    run_pipeline,
)

__all__ = [
    "PIPELINE_STAGES",
    "PIPELINE_STATE_PATH",
    "build_idle_state",
    "build_initial_running_state",
    "read_pipeline_state",
    "run_pipeline",
]
