"""Testes do pipeline de preparacao de dados (Parte 2 - UCI 697)."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.data_preparation import preprocess

RAIZ = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def prepared_outputs():
    """Executa preprocess.py e retorna os caminhos e dataframes gerados."""
    result = subprocess.run(
        [sys.executable, str(RAIZ / "src" / "data_preparation" / "preprocess.py")],
        cwd=RAIZ,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"preprocess.py falhou:\n{result.stdout}\n{result.stderr}"

    params = yaml.safe_load((RAIZ / "params.yaml").read_text(encoding="utf-8"))["prepare"]
    processed_dir = RAIZ / "data" / "processed"
    paths = {
        "train": processed_dir / "train.parquet",
        "val": processed_dir / "val.parquet",
        "test": processed_dir / "test.parquet",
        "schema": RAIZ / "contracts" / "feature_schema.json",
        "manifest": RAIZ / "data" / "manifests" / f"processed_v{params['version']}.json",
    }
    dfs = {name: pd.read_parquet(paths[name]) for name in ("train", "val", "test")}
    return params, paths, dfs


def test_stratified_parquet_splits(prepared_outputs):
    """C1: train/val/test.parquet existem, respeitam proporcoes de params.yaml e 30 features + target."""
    params, paths, dfs = prepared_outputs
    for split_name in ("train", "val", "test"):
        assert paths[split_name].exists(), f"{paths[split_name]} nao encontrado"

    total_rows = sum(len(df) for df in dfs.values())
    assert total_rows > 0

    expected_val = params["split"]["val_size"]
    expected_test = params["split"]["test_size"]
    expected_train = 1.0 - expected_val - expected_test

    assert abs(len(dfs["train"]) / total_rows - expected_train) < 0.01
    assert abs(len(dfs["val"]) / total_rows - expected_val) < 0.01
    assert abs(len(dfs["test"]) / total_rows - expected_test) < 0.01

    expected_cols = preprocess.NOMES + ["target"]
    for split_name, df in dfs.items():
        assert list(df.columns) == expected_cols, f"Colunas inesperadas em {split_name}"
        assert df["target"].dtype == "int8"
        assert set(df["target"].unique()).issubset({0, 1})
        assert df.isna().sum().sum() == 0


def test_zero_overlap_and_stratification(prepared_outputs):
    """C2: zero sobreposicao entre splits e taxa de Dropout dentro de 1.5 p.p."""
    _, _, dfs = prepared_outputs
    feature_cols = preprocess.NOMES

    row_sets = {
        name: set(df[feature_cols].itertuples(index=False, name=None))
        for name, df in dfs.items()
    }
    assert len(row_sets["train"] & row_sets["val"]) == 0
    assert len(row_sets["train"] & row_sets["test"]) == 0
    assert len(row_sets["val"] & row_sets["test"]) == 0

    rates = {name: float(df["target"].mean()) for name, df in dfs.items()}
    max_diff = max(rates.values()) - min(rates.values())
    assert max_diff <= 0.015, f"Diferenca de taxa Dropout acima de 1.5 p.p.: {rates}"


def test_feature_schema_contract(prepared_outputs):
    """C3: contracts/feature_schema.json lista 30 features ordenadas e definicao de target."""
    _, paths, _ = prepared_outputs
    schema_path = paths["schema"]
    assert schema_path.exists()

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    features = schema["features"]
    assert len(features) == 30
    assert [f["name"] for f in features] == preprocess.NOMES

    for expected, actual in zip(preprocess.FEATURES, features):
        raw_name, name, ftype, dtype = expected
        assert actual["raw_name"] == raw_name
        assert actual["name"] == name
        assert actual["type"] == ftype
        assert actual["dtype"] == dtype

    target = schema["target"]
    assert target["name"] == "target"
    assert target["dtype"] == "int8"
    assert target["mapping"]["Dropout"] == 1
    assert target["mapping"]["Graduate"] == 0


def test_processed_manifest_lineage(prepared_outputs):
    """C4: processed_v1.0.0.json registra linhagem raw SHA-256, contagens, taxas e hashes Parquet."""
    params, paths, dfs = prepared_outputs
    manifest_path = paths["manifest"]
    assert manifest_path.exists()

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    raw_manifest_path = RAIZ / params["raw_manifest"]
    raw_manifest = json.loads(raw_manifest_path.read_text(encoding="utf-8"))

    lineage = manifest["lineage"]
    assert lineage["raw_manifest"] == params["raw_manifest"]
    assert lineage["raw_manifest_sha256"] == _sha256(raw_manifest_path)
    assert lineage["raw_data_sha256"] == raw_manifest["sha256"]

    splits = manifest["splits"]
    for name in ("train", "val", "test"):
        entry = splits[name]
        assert entry["rows"] == len(dfs[name])
        assert abs(entry["dropout_rate"] - float(dfs[name]["target"].mean())) < 1e-5
        assert entry["sha256"] == _sha256(paths[name])


def test_missing_raw_exits_with_extract_hint(tmp_path):
    """C5: ausencia de data/raw/data.csv encerra com codigo != 0 e orienta python scripts/extract.py."""
    missing_csv = tmp_path / "data" / "raw" / "data.csv"
    script = (
        "import pathlib; "
        "from src.data_preparation import preprocess; "
        f"preprocess.RAW_CSV = pathlib.Path(r'{missing_csv}'); "
        "preprocess.main()"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=RAIZ,
        capture_output=True,
        text=True,
    )
    output = result.stdout + "\n" + result.stderr
    assert result.returncode == 1
    assert "python scripts/extract.py" in output
    assert "FileNotFoundError" not in output


def test_invalid_split_sizes_raises_value_error(tmp_path, monkeypatch):
    """Edge case: val_size + test_size >= 1.0 levanta ValueError antes de gravar arquivos."""
    bad_params = tmp_path / "params.yaml"
    bad_params.write_text(
        yaml.safe_dump(
            {
                "prepare": {
                    "version": "1.0.0",
                    "raw_manifest": "data/manifests/raw_v1.0.0.json",
                    "seed": 42,
                    "classes_mantidas": ["Graduate", "Dropout"],
                    "classe_positiva": "Dropout",
                    "split": {"val_size": 0.6, "test_size": 0.4},
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "data" / "raw").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "data.csv").write_text("dummy\n", encoding="utf-8")

    monkeypatch.setattr(preprocess, "RAIZ", tmp_path)
    monkeypatch.setattr(preprocess, "RAW_CSV", tmp_path / "data" / "raw" / "data.csv")

    with pytest.raises(ValueError):
        preprocess.main()

    assert not (tmp_path / "data" / "processed").exists()
    assert not (tmp_path / "contracts").exists()


def test_requirements_declares_pipeline_deps():
    """C6: requirements.txt declara todas as dependencias obrigatorias do pipeline."""
    req_path = RAIZ / "requirements.txt"
    assert req_path.exists()
    declared = {
        line.strip().split("==")[0].split(">=")[0].split("<=")[0].lower()
        for line in req_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    expected = {"pandas", "pyarrow", "pyyaml", "scikit-learn", "dvc", "matplotlib", "seaborn"}
    assert expected.issubset(declared)


def test_gitignore_allows_processed_dvc():
    """C7: .gitignore permite *.dvc em data/processed/ mas ignora arquivos .parquet."""
    res_dvc = subprocess.run(
        ["git", "check-ignore", "data/processed/train.parquet.dvc"],
        cwd=RAIZ,
        capture_output=True,
        text=True,
    )
    assert res_dvc.returncode != 0

    res_parquet = subprocess.run(
        ["git", "check-ignore", "data/processed/train.parquet"],
        cwd=RAIZ,
        capture_output=True,
        text=True,
    )
    assert res_parquet.returncode == 0


def test_dvc_yaml_prepare_stage():
    """C8: dvc.yaml define o estagio prepare com cmd, deps, params e outs esperados."""
    dvc_path = RAIZ / "dvc.yaml"
    assert dvc_path.exists()

    dvc_cfg = yaml.safe_load(dvc_path.read_text(encoding="utf-8"))
    assert "stages" in dvc_cfg and "prepare" in dvc_cfg["stages"]
    stage = dvc_cfg["stages"]["prepare"]

    assert "preprocess.py" in stage["cmd"]
    assert "src/data_preparation/preprocess.py" in stage["deps"]
    assert "data/raw/data.csv" in stage["deps"]
    assert "prepare" in stage["params"]

    outs = {
        next(iter(item)) if isinstance(item, dict) else item
        for item in stage["outs"]
    }
    expected_outs = {
        "data/processed/train.parquet",
        "data/processed/val.parquet",
        "data/processed/test.parquet",
        "contracts/feature_schema.json",
        "data/manifests/processed_v1.0.0.json",
    }
    assert expected_outs.issubset(outs)

