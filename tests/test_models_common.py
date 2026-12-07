#Testes de src/modeling/common.py e baseline.py usando dados sinteticos.

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling import baseline
from src.modeling.common import (
    calcular_metricas,
    carregar_schema,
    carregar_split,
    construir_preprocessador,
    nomes_por_tipo,
)


def _df_sintetico(schema: dict, n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dados = {}
    for f in schema["features"]:
        if f["type"] == "binary":
            dados[f["name"]] = rng.integers(0, 2, n)
        elif f["type"] == "categorical":
            dados[f["name"]] = rng.integers(1, 6, n)
        else:
            dados[f["name"]] = rng.normal(10, 3, n)
    df = pd.DataFrame(dados)
    df[schema["target"]["name"]] = rng.integers(0, 2, n).astype("int8")
    return df


@pytest.fixture()
def schema():
    return carregar_schema()


@pytest.fixture()
def processed_dir(tmp_path, schema):
    for i, nome in enumerate(("train", "val", "test")):
        _df_sintetico(schema, 80, i).to_parquet(tmp_path / f"{nome}.parquet")
    return tmp_path


def test_schema_tem_30_features(schema):
    raiz = Path(__file__).resolve().parents[1]
    assert (raiz / "src" / "modeling" / "common.py").exists()
    assert (raiz / "src" / "modeling" / "baseline.py").exists()
    assert not (raiz / "src" / "models").exists()
    assert schema["n_features"] == 30
    assert sum(len(v) for v in nomes_por_tipo(schema).values()) == 30


def test_carregar_split_respeita_ordem_do_contrato(schema, processed_dir):
    X, y = carregar_split("train", schema, processed_dir)
    assert list(X.columns) == [f["name"] for f in schema["features"]]
    assert len(X) == len(y) == 80
    assert set(y.unique()) <= {0, 1}


def test_carregar_split_invalido(schema, processed_dir):
    with pytest.raises(ValueError):
        carregar_split("holdout", schema, processed_dir)


def test_carregar_split_arquivo_ausente(schema, tmp_path):
    with pytest.raises(FileNotFoundError):
        carregar_split("train", schema, tmp_path)


def test_pipeline_treina_e_preve(schema, processed_dir):
    X_tr, y_tr = carregar_split("train", schema, processed_dir)
    X_va, y_va = carregar_split("val", schema, processed_dir)

    modelo = Pipeline(
        [
            ("prep", construir_preprocessador(schema)),
            ("clf", LogisticRegression(max_iter=500)),
        ]
    )
    modelo.fit(X_tr, y_tr)
    proba = modelo.predict_proba(X_va)[:, 1]

    assert proba.shape == (len(X_va),)
    m = calcular_metricas(y_va, proba)
    assert set(m) == {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
    assert all(0.0 <= v <= 1.0 for v in m.values())


def test_preprocessador_ignora_categoria_nova(schema, processed_dir):
    X_tr, y_tr = carregar_split("train", schema, processed_dir)
    prep = construir_preprocessador(schema).fit(X_tr)
    X_novo = X_tr.head(3).copy()
    X_novo["course"] = 9999  #categoria nova
    assert prep.transform(X_novo).shape[0] == 3


def test_metricas_com_predicao_perfeita():
    y = np.array([0, 0, 1, 1])
    m = calcular_metricas(y, np.array([0.1, 0.2, 0.8, 0.9]))
    assert m["f1"] == m["recall"] == m["precision"] == m["roc_auc"] == 1.0


def test_baseline_nao_carrega_split_test(schema, tmp_path, monkeypatch, capsys):
    for i, nome in enumerate(("train", "val")):
        _df_sintetico(schema, 80, i).to_parquet(tmp_path / f"{nome}.parquet")

    assert not (tmp_path / "test.parquet").exists()

    splits_chamados = []

    def _carregar_split_sem_test(nome, schema_arg=None, processed_dir=tmp_path):
        splits_chamados.append(nome)
        return carregar_split(nome, schema_arg, processed_dir=tmp_path)

    monkeypatch.setattr(baseline, "carregar_split", _carregar_split_sem_test)
    monkeypatch.setattr(
        baseline,
        "carregar_todos",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("carregar_todos nao deve ser chamado")),
        raising=False,
    )

    baseline.main()

    captured = capsys.readouterr().out
    assert splits_chamados == ["train", "val"]
    assert "test" not in splits_chamados
    assert "[baseline/train]" in captured
    assert "[baseline/val]" in captured
    assert "baseline/test" not in captured
