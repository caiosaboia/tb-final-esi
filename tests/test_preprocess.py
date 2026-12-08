"""Testes do pipeline de preparacao de dados (Parte 2 - UCI 697)."""

import base64
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

from nbclient import NotebookClient
import nbformat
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
    """C3: contracts/feature_schema.json lista 30 features ordenadas, definicao de target e dtypes nos Parquets."""
    _, paths, dfs = prepared_outputs
    schema_path = paths["schema"]
    assert schema_path.exists()

    expected_contract = [
        ("marital_status", "Marital status", "categorical", "int64"),
        ("application_mode", "Application mode", "categorical", "int64"),
        ("application_order", "Application order", "numeric", "int64"),
        ("course", "Course", "categorical", "int64"),
        ("daytime_evening_attendance", "Daytime/evening attendance", "binary", "int64"),
        ("previous_qualification", "Previous qualification", "categorical", "int64"),
        ("previous_qualification_grade", "Previous qualification (grade)", "numeric", "float64"),
        ("nationality", "Nacionality", "categorical", "int64"),
        ("mothers_qualification", "Mother's qualification", "categorical", "int64"),
        ("fathers_qualification", "Father's qualification", "categorical", "int64"),
        ("mothers_occupation", "Mother's occupation", "categorical", "int64"),
        ("fathers_occupation", "Father's occupation", "categorical", "int64"),
        ("admission_grade", "Admission grade", "numeric", "float64"),
        ("displaced", "Displaced", "binary", "int64"),
        ("educational_special_needs", "Educational special needs", "binary", "int64"),
        ("debtor", "Debtor", "binary", "int64"),
        ("tuition_fees_up_to_date", "Tuition fees up to date", "binary", "int64"),
        ("gender", "Gender", "binary", "int64"),
        ("scholarship_holder", "Scholarship holder", "binary", "int64"),
        ("age_at_enrollment", "Age at enrollment", "numeric", "int64"),
        ("international", "International", "binary", "int64"),
        ("cu_1st_credited", "Curricular units 1st sem (credited)", "numeric", "int64"),
        ("cu_1st_enrolled", "Curricular units 1st sem (enrolled)", "numeric", "int64"),
        ("cu_1st_evaluations", "Curricular units 1st sem (evaluations)", "numeric", "int64"),
        ("cu_1st_approved", "Curricular units 1st sem (approved)", "numeric", "int64"),
        ("cu_1st_grade", "Curricular units 1st sem (grade)", "numeric", "float64"),
        ("cu_1st_without_evaluations", "Curricular units 1st sem (without evaluations)", "numeric", "int64"),
        ("unemployment_rate", "Unemployment rate", "numeric", "float64"),
        ("inflation_rate", "Inflation rate", "numeric", "float64"),
        ("gdp", "GDP", "numeric", "float64"),
    ]

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    features = schema["features"]
    assert len(features) == 30
    assert [
        (f["name"], f["raw_name"], f["type"], f["dtype"]) for f in features
    ] == expected_contract

    target = schema["target"]
    assert target["name"] == "target"
    assert target["raw_name"] == "Target"
    assert target["dtype"] == "int8"
    assert target["mapping"] == {"Dropout": 1, "Graduate": 0}

    expected_cols = [f["name"] for f in features] + [target["name"]]
    for split_name, df in dfs.items():
        assert list(df.columns) == expected_cols, f"Ordem de colunas diverge do schema em {split_name}"
        for f in features:
            assert str(df[f["name"]].dtype) == f["dtype"], (
                f"Dtype de {f['name']} em {split_name}: esperado {f['dtype']}, obtido {df[f['name']].dtype}"
            )
        assert str(df[target["name"]].dtype) == target["dtype"]


def test_dedup_prevents_exact_and_conflicting_label_leakage():
    """Edge case: limpar() deduplica por features (exatas e rotulo conflitante) evitando leakage entre splits."""
    params = {
        "classes_mantidas": ["Graduate", "Dropout"],
        "classe_positiva": "Dropout",
    }
    base_rows = []
    for i in range(20):
        row = {
            raw_name: float(i) + 0.5 if dtype == "float64" else (i % 2 if ftype == "binary" else i)
            for raw_name, _, ftype, dtype in preprocess.FEATURES
        }
        row["Target"] = "Dropout" if i < 10 else "Graduate"
        base_rows.append(row)

    exact_dups = [dict(base_rows[i]) for i in range(5)]
    conflicting_dups = []
    for i in range(5, 10):
        flipped = dict(base_rows[i])
        flipped["Target"] = "Graduate"
        conflicting_dups.append(flipped)

    df_raw = pd.DataFrame(base_rows + exact_dups + conflicting_dups)
    cleaned = preprocess.limpar(df_raw, params)

    assert len(cleaned) == 20
    assert cleaned.duplicated(subset=preprocess.NOMES).sum() == 0

    train_df, val_df, test_df = preprocess.dividir_estratificado(
        cleaned, val_size=0.2, test_size=0.2, seed=42
    )
    assert len(train_df) + len(val_df) + len(test_df) == 20

    sets = {
        name: set(split_df[preprocess.NOMES].itertuples(index=False, name=None))
        for name, split_df in (("train", train_df), ("val", val_df), ("test", test_df))
    }
    assert len(sets["train"] & sets["val"]) == 0
    assert len(sets["train"] & sets["test"]) == 0
    assert len(sets["val"] & sets["test"]) == 0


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
    """C5: ausencia de data/raw/data.csv encerra com codigo != 0 e orienta uv run python scripts/extract.py."""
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
    assert "uv run python scripts/extract.py" in output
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


def test_pyproject_declares_pipeline_deps_and_uv_lock():
    """C6: pyproject.toml declara todas as dependencias obrigatorias e uv.lock/.python-version existem."""
    import re
    import tomllib

    pyproject_path = RAIZ / "pyproject.toml"
    assert pyproject_path.exists()
    assert (RAIZ / "uv.lock").exists()
    assert (RAIZ / ".python-version").exists()
    assert not (RAIZ / "requirements.txt").exists()

    cfg = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    raw_deps = list(cfg["project"]["dependencies"]) + list(
        cfg.get("dependency-groups", {}).get("dev", [])
    )
    declared = {
        re.split(r"[<>=!~;\[\s]", dep.strip(), maxsplit=1)[0].lower()
        for dep in raw_deps
        if dep.strip()
    }
    expected = {
        "pandas",
        "pyarrow",
        "pyyaml",
        "scikit-learn",
        "dvc",
        "matplotlib",
        "seaborn",
        "mlflow",
        "xgboost",
        "lightgbm",
        "shap",
        "joblib",
        "fastapi",
        "uvicorn",
        "pytest",
        "httpx",
    }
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


def test_eda_notebook_valid_and_executed():
    """C9: notebooks/01_eda_uci697.ipynb existe, e nbformat valido, executado do inicio ao fim sem erros e com tabelas/graficos."""
    nb_path = RAIZ / "notebooks" / "01_eda_uci697.ipynb"
    assert nb_path.exists(), f"Notebook nao encontrado em {nb_path}"

    raw_json = json.loads(nb_path.read_text(encoding="utf-8"))
    assert isinstance(raw_json, dict) and "cells" in raw_json

    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 4, "Notebook deve conter celulas de codigo cobrindo todas as secoes da EDA"

    exec_counts = [c.execution_count for c in code_cells]
    assert all(ec is not None for ec in exec_counts), "Todas as celulas de codigo devem estar executadas"
    assert exec_counts == list(range(1, len(code_cells) + 1)), (
        f"Execucao deve ser sequencial de cima a baixo (1..N), obtido: {exec_counts}"
    )

    png_payloads = []
    html_tables = []
    text_fragments = []
    all_code_source = "\n".join(c.source for c in code_cells)

    for idx, cell in enumerate(code_cells, start=1):
        assert len(cell.outputs) > 0, f"Celula de codigo #{idx} executada sem outputs"
        for out in cell.outputs:
            assert out.output_type != "error", (
                f"Celula #{idx} contem erro: {out.get('ename')}: {out.get('evalue')}"
            )
            if out.output_type == "stream":
                text_fragments.append(out.get("text", ""))
            elif out.output_type in ("display_data", "execute_result"):
                data = out.get("data", {})
                if "image/png" in data and data["image/png"].strip():
                    png_bytes = base64.b64decode(data["image/png"])
                    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n"), "Payload image/png invalido"
                    png_payloads.append(png_bytes)
                if "text/html" in data and "<table" in data["text/html"]:
                    html_tables.append(data["text/html"])
                if "text/plain" in data:
                    text_fragments.append(data["text/plain"])

    assert len(png_payloads) >= 3, (
        f"Esperados pelo menos 3 graficos image/png (classes, 1o sem, correlacoes), encontrados {len(png_payloads)}"
    )
    assert len(html_tables) >= 4, (
        f"Esperadas tabelas HTML de resumo para classes, qualidade, 1o sem e correlacoes, encontradas {len(html_tables)}"
    )

    for required_input in ("data/raw/data.csv", "data/processed/train.parquet", "contracts/feature_schema.json"):
        assert required_input in all_code_source, f"Notebook deve consumir {required_input}"

    combined_outputs = "\n".join(text_fragments + html_tables)
    for token in (
        "Dropout",
        "Graduate",
        "Enrolled",
        "Valores ausentes (NaN)",
        "Duplicatas",
        "cu_1st_approved",
        "cu_1st_grade",
        "tuition_fees_up_to_date",
        "age_at_enrollment",
        "pearson_r",
        "2nd sem",
    ):
        assert token in combined_outputs, f"Output esperado '{token}' ausente nos resultados executados do notebook"

    # Reexecuta copia em memoria de cima a baixo (sem sujar a working tree) para provar AC 1
    nb_live = copy.deepcopy(nb)
    for cell in nb_live.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None

    client = NotebookClient(
        nb_live,
        timeout=120,
        kernel_name="python3",
        resources={"metadata": {"path": str(RAIZ)}},
    )
    client.execute()

    for idx, cell in enumerate((c for c in nb_live.cells if c.cell_type == "code"), start=1):
        assert cell.execution_count == idx
        assert len(cell.outputs) > 0
        assert all(out.output_type != "error" for out in cell.outputs)



