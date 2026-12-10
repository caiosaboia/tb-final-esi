"""Orquestrador explicito das 5 etapas da pipeline MLOps com estado persistido.

Execucao:
    uv run python -m src.pipeline.runner [--dataset-version X.Y.Z] [--seed N] [--skip-extract]
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any
from uuid import uuid4

from src.modeling.common import RAIZ, proxima_versao_minor

PIPELINE_STATE_PATH = RAIZ / "artifacts" / "pipeline_state.json"
PIPELINE_STAGES = (
    "extract",
    "preprocess",
    "experiments",
    "train_champion",
    "interpretability",
)
_SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+$")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_state_atomic(
    state: dict[str, Any],
    state_path: Path = PIPELINE_STATE_PATH,
) -> None:
    """Persiste o estado da pipeline via escrita atomica (<path>.tmp -> os.replace)."""
    state_path = Path(state_path)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_name(f"{state_path.name}.tmp")
    tmp_path.write_text(
        json.dumps(state, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp_path, state_path)


def build_idle_state() -> dict[str, Any]:
    """Retorna representacao inicial quando nenhuma execucao foi iniciada."""
    return {
        "run_id": None,
        "status": "idle",
        "dataset_version": None,
        "seed": None,
        "skip_extract": None,
        "current_stage": None,
        "started_at": None,
        "finished_at": None,
        "error": None,
        "stages": [
            {
                "name": stage_name,
                "status": "pending",
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
                "detail": None,
            }
            for stage_name in PIPELINE_STAGES
        ],
    }


def build_initial_running_state(
    dataset_version: str,
    seed: int,
    skip_extract: bool,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Cria o payload inicial com status 'running' para uma nova execucao."""
    return {
        "run_id": run_id or uuid4().hex[:12],
        "status": "running",
        "dataset_version": dataset_version,
        "seed": seed,
        "skip_extract": skip_extract,
        "current_stage": PIPELINE_STAGES[0],
        "started_at": _utc_now_iso(),
        "finished_at": None,
        "error": None,
        "stages": [
            {
                "name": stage_name,
                "status": "pending",
                "started_at": None,
                "finished_at": None,
                "duration_seconds": None,
                "detail": None,
            }
            for stage_name in PIPELINE_STAGES
        ],
    }


def read_pipeline_state(state_path: Path = PIPELINE_STATE_PATH) -> dict[str, Any]:
    """Le pipeline_state.json retornando estado 'idle' se ausente ou invalido."""
    state_path = Path(state_path)
    if not state_path.is_file():
        return build_idle_state()
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "status" in data:
            return data
    except (OSError, ValueError):
        pass
    return build_idle_state()


def _tail_error(exc: subprocess.CalledProcessError, limit: int = 1500) -> str:
    combined = "\n".join(
        part.strip()
        for part in (exc.stderr or "", exc.stdout or "")
        if part and part.strip()
    )
    if not combined:
        return f"Subprocesso encerrou com codigo {exc.returncode}"
    return combined[-limit:]


def _run_subprocess(cmd: list[str], cwd: Path) -> None:
    subprocess.run(
        cmd,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=True,
    )


def _stage_commands(
    stage_name: str,
    dataset_version: str,
    seed: int,
) -> list[list[str]]:
    if stage_name == "extract":
        return [
            [sys.executable, "scripts/extract.py"],
            [sys.executable, "scripts/manifest.py"],
        ]
    if stage_name == "preprocess":
        return [
            [
                sys.executable,
                "src/data_preparation/preprocess.py",
                "--version",
                dataset_version,
                "--seed",
                str(seed),
            ]
        ]
    if stage_name == "experiments":
        return [
            [
                sys.executable,
                "-m",
                "src.modeling.experiments",
                "--seed",
                str(seed),
            ]
        ]
    if stage_name == "train_champion":
        return [
            [
                sys.executable,
                "-m",
                "src.modeling.train_champion",
                "--seed",
                str(seed),
            ]
        ]
    if stage_name == "interpretability":
        return [[sys.executable, "-m", "src.modeling.interpretability"]]
    raise ValueError(f"Etapa desconhecida: {stage_name!r}")


def run_pipeline(
    dataset_version: str | None = None,
    seed: int = 42,
    skip_extract: bool = True,
    state_path: Path = PIPELINE_STATE_PATH,
    raiz: Path = RAIZ,
    initial_state: dict[str, Any] | None = None,
    before_complete: Callable[[], Any] | None = None,
) -> dict[str, Any]:
    """Executa as 5 etapas da pipeline via subprocessos e persiste o estado a cada transicao."""
    raiz = Path(raiz)
    state_path = Path(state_path)

    if dataset_version is None:
        dataset_version = proxima_versao_minor(raiz / "data" / "manifests")
    if not _SEMVER_RE.fullmatch(dataset_version):
        raise ValueError(
            f"dataset_version invalida: {dataset_version!r}. Use formato X.Y.Z."
        )

    seed = int(seed)
    if seed < 0 or seed > 2_147_483_647:
        raise ValueError(f"seed fora do intervalo [0, 2147483647]: {seed}")

    state = (
        initial_state
        if initial_state is not None
        else build_initial_running_state(dataset_version, seed, skip_extract)
    )
    write_state_atomic(state, state_path)

    raw_csv = raiz / "data" / "raw" / "data.csv"
    stages_by_name = {item["name"]: item for item in state["stages"]}

    for stage_name in PIPELINE_STAGES:
        stage = stages_by_name[stage_name]
        state["current_stage"] = stage_name

        if stage_name == "extract" and skip_extract and raw_csv.exists():
            now = _utc_now_iso()
            stage["status"] = "skipped"
            stage["started_at"] = now
            stage["finished_at"] = now
            stage["duration_seconds"] = 0.0
            stage["detail"] = "data/raw/data.csv ja existe (skip_extract=True)"
            write_state_atomic(state, state_path)
            continue

        stage["status"] = "running"
        stage["started_at"] = _utc_now_iso()
        stage["detail"] = None
        write_state_atomic(state, state_path)

        t0 = time.monotonic()
        try:
            for cmd in _stage_commands(stage_name, dataset_version, seed):
                _run_subprocess(cmd, cwd=raiz)
        except subprocess.CalledProcessError as exc:
            err_msg = _tail_error(exc)
            stage["status"] = "failed"
            stage["finished_at"] = _utc_now_iso()
            stage["duration_seconds"] = round(time.monotonic() - t0, 3)
            stage["detail"] = err_msg
            state["status"] = "failed"
            state["finished_at"] = _utc_now_iso()
            state["error"] = f"[{stage_name}] {err_msg}"
            write_state_atomic(state, state_path)
            raise
        except Exception as exc:
            err_msg = str(exc)
            stage["status"] = "failed"
            stage["finished_at"] = _utc_now_iso()
            stage["duration_seconds"] = round(time.monotonic() - t0, 3)
            stage["detail"] = err_msg
            state["status"] = "failed"
            state["finished_at"] = _utc_now_iso()
            state["error"] = f"[{stage_name}] {err_msg}"
            write_state_atomic(state, state_path)
            raise

        stage["status"] = "completed"
        stage["finished_at"] = _utc_now_iso()
        stage["duration_seconds"] = round(time.monotonic() - t0, 3)
        stage["detail"] = "OK"
        write_state_atomic(state, state_path)

    if before_complete is not None:
        try:
            before_complete()
        except Exception as exc:
            state["status"] = "failed"
            state["finished_at"] = _utc_now_iso()
            state["error"] = f"[reload] {exc}"
            write_state_atomic(state, state_path)
            raise

    state["status"] = "completed"
    state["current_stage"] = None
    state["finished_at"] = _utc_now_iso()
    write_state_atomic(state, state_path)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Executa a pipeline completa MLOps (extract -> interpretability)."
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default=None,
        help="Versao semver do dataset processed (ex: 1.1.0). Default: auto-bump minor.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Seed aleatoria para split e modelos (default: 42).",
    )
    parser.add_argument(
        "--skip-extract",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pula download raw se data/raw/data.csv ja existir (default: True).",
    )
    args = parser.parse_args()

    try:
        state = run_pipeline(
            dataset_version=args.dataset_version,
            seed=args.seed,
            skip_extract=args.skip_extract,
        )
    except Exception as exc:
        print(f"Pipeline falhou: {exc}", file=sys.stderr)
        sys.exit(1)

    print(
        f"Pipeline concluida com sucesso: dataset v{state['dataset_version']} "
        f"(seed={state['seed']}, run_id={state['run_id']})"
    )


if __name__ == "__main__":
    main()
