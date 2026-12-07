"""Testes de integracao do pipeline de modelagem (Parte 3 - MLflow, Campeao e Binario)."""

from __future__ import annotations

import json
import re
import struct
import subprocess
from pathlib import Path

import joblib
import matplotlib.image as mpimg
import mlflow
import numpy as np
import pandas as pd
import pytest
import shap
from sklearn.metrics import confusion_matrix

from src.modeling import experiments, interpretability, train_champion
from src.modeling.common import carregar_schema, carregar_split

RAIZ = Path(__file__).resolve().parents[1]
METRIC_KEYS = {"accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"}
EXPECTED_FAMILIES = {"logistic_regression", "random_forest", "xgboost", "lightgbm"}


def test_gitignore_mlflow_and_artifacts():
    """C3: .gitignore ignora mlruns/, mlflow.db e artifacts/*.joblib mas rastreia JSON/MD/PNG."""
    ignored_paths = [
        "mlruns/",
        "mlflow.db",
        "artifacts/model.joblib",
    ]
    for path in ignored_paths:
        res = subprocess.run(
            ["git", "check-ignore", path],
            cwd=RAIZ,
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"{path} deveria ser ignorado pelo .gitignore"

    tracked_paths = [
        "artifacts/experiment_report.json",
        "artifacts/model_metadata.json",
        "artifacts/error_analysis.md",
        "artifacts/shap_summary.png",
    ]
    for path in tracked_paths:
        res = subprocess.run(
            ["git", "check-ignore", path],
            cwd=RAIZ,
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"{path} nao deve ser ignorado pelo .gitignore"


def test_experiment_report_four_families_ranked():
    """C4: experiment_report.json ranqueia as 4 familias por F1 em val com linhagem e runs no MLflow."""
    report_path = RAIZ / "artifacts" / "experiment_report.json"
    assert report_path.exists(), "artifacts/experiment_report.json nao encontrado"

    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(
        (RAIZ / "data" / "manifests" / "processed_v1.0.0.json").read_text(encoding="utf-8")
    )

    assert report["dataset_version"] == manifest["version"]
    assert report["dataset_train_sha256"] == manifest["splits"]["train"]["sha256"]
    assert report["selection_metric"] == "f1"

    ranking = report["ranking"]
    assert len(ranking) == 4
    assert {item["model_name"] for item in ranking} == EXPECTED_FAMILIES
    assert report["champion_model"] == ranking[0]["model_name"]

    scores = []
    client = mlflow.tracking.MlflowClient(tracking_uri=experiments.get_tracking_uri(RAIZ))
    for expected_rank, entry in enumerate(ranking, start=1):
        assert entry["rank"] == expected_rank
        assert entry["mlflow_run_id"]
        assert isinstance(entry["params"], dict) and entry["params"]

        metrics = entry["val_metrics"]
        assert set(metrics) == METRIC_KEYS
        assert all(0.0 <= float(val) <= 1.0 for val in metrics.values())
        scores.append((metrics["f1"], metrics["roc_auc"], metrics["pr_auc"]))

        run = client.get_run(entry["mlflow_run_id"])
        assert set(run.data.metrics) == METRIC_KEYS
        assert run.data.tags["dataset_version"] == manifest["version"]
        assert run.data.tags["dataset_train_sha256"] == manifest["splits"]["train"]["sha256"]

    assert scores == sorted(scores, reverse=True)


def test_experiments_missing_train_parquet_raises(tmp_path):
    """Edge case: ausencia de train.parquet falha rapido com FileNotFoundError orientando extract/preprocess."""
    with pytest.raises(FileNotFoundError) as exc_info:
        experiments.run_experiments(
            processed_dir=tmp_path,
            report_path=tmp_path / "artifacts" / "experiment_report.json",
            raiz=tmp_path,
        )
    msg = str(exc_info.value)
    assert "extract.py" in msg
    assert "preprocess.py" in msg


def test_model_metadata_contract_and_threshold():
    """C5: model_metadata.json contem contrato completo, threshold em [0.10, 0.90], run_id MLflow e metricas."""
    metadata_path = RAIZ / "artifacts" / "model_metadata.json"
    report_path = RAIZ / "artifacts" / "experiment_report.json"
    assert metadata_path.exists(), "artifacts/model_metadata.json nao encontrado"
    assert report_path.exists(), "artifacts/experiment_report.json nao encontrado"

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    schema = carregar_schema()
    manifest = json.loads(
        (RAIZ / "data" / "manifests" / "processed_v1.0.0.json").read_text(encoding="utf-8")
    )

    assert metadata["model_name"] == report["champion_model"]
    assert metadata["model_version"] == "1.0.0"
    assert metadata["mlflow_run_id"]
    assert 0.10 <= float(metadata["decision_threshold"]) <= 0.90
    assert isinstance(metadata["best_params"], dict) and metadata["best_params"]
    assert metadata["dataset_version"] == manifest["version"]
    assert metadata["dataset_sha256"] == manifest["splits"]["train"]["sha256"]
    assert metadata["features"] == [f["name"] for f in schema["features"]]
    assert len(metadata["features"]) == 30

    for split_key in ("val_metrics", "test_metrics"):
        assert set(metadata[split_key]) == METRIC_KEYS
        assert all(0.0 <= float(v) <= 1.0 for v in metadata[split_key].values())

    client = mlflow.tracking.MlflowClient(tracking_uri=experiments.get_tracking_uri(RAIZ))
    run = client.get_run(metadata["mlflow_run_id"])
    assert run.data.tags["stage"] == "champion"
    assert run.data.tags["dataset_version"] == manifest["version"]
    assert "test_f1" in run.data.metrics
    assert "val_f1" in run.data.metrics


def test_model_joblib_inference_and_unseen_categories():
    """C6: artifacts/model.joblib carrega via joblib e prediz probabilidades validas mesmo com categorias ineditas."""
    model_path = RAIZ / "artifacts" / "model.joblib"
    assert model_path.exists(), "artifacts/model.joblib nao encontrado"

    pipeline = joblib.load(model_path)
    schema = carregar_schema()
    X_test, _ = carregar_split("test", schema)
    amostra = X_test.head(5).copy()

    probas = pipeline.predict_proba(amostra)
    assert probas.shape == (5, 2)
    assert np.all((probas >= 0.0) & (probas <= 1.0))
    assert np.allclose(probas.sum(axis=1), 1.0)

    # Categorias ineditas nao vistas no treino devem ser tratadas sem excecao
    inedito = amostra.copy()
    inedito["course"] = 99999
    inedito["application_mode"] = 88888
    inedito["marital_status"] = 77777
    probas_ineditas = pipeline.predict_proba(inedito)
    assert probas_ineditas.shape == (5, 2)
    assert np.all((probas_ineditas >= 0.0) & (probas_ineditas <= 1.0))


def test_train_champion_missing_report_raises(tmp_path):
    """C7: train_champion falha rapido com FileNotFoundError se experiment_report.json estiver ausente."""
    with pytest.raises(FileNotFoundError) as exc_info:
        train_champion.train_champion(
            report_path=tmp_path / "artifacts" / "experiment_report.json",
            processed_dir=tmp_path,
            model_path=tmp_path / "artifacts" / "model.joblib",
            metadata_path=tmp_path / "artifacts" / "model_metadata.json",
            raiz=tmp_path,
        )
    assert "uv run python -m src.modeling.experiments" in str(exc_info.value)


def test_tunar_campeao_nao_depende_do_split_test():
    """Garante que tuning e otimizacao de threshold usam exclusivamente train e val."""
    schema = carregar_schema()
    X_train, y_train = carregar_split("train", schema)
    X_val, y_val = carregar_split("val", schema)

    pipeline, best_params, _, threshold, val_metrics = train_champion.tunar_campeao_em_val(
        champion_model="logistic_regression",
        schema=schema,
        X_train=X_train.head(120),
        y_train=y_train.head(120),
        X_val=X_val.head(60),
        y_val=y_val.head(60),
    )
    assert 0.10 <= threshold <= 0.90
    assert "C" in best_params
    assert set(val_metrics) == METRIC_KEYS
    assert pipeline.predict_proba(X_val.head(5)).shape == (5, 2)


def _validar_estrutura_png(png_path: Path) -> tuple[int, int]:
    """Valida assinatura PNG, cabecalho IHDR, chunk final IEND e variancia de pixels."""
    assert png_path.exists(), f"{png_path} nao encontrado"
    raw = png_path.read_bytes()
    assert len(raw) > 10_000, f"{png_path} muito pequeno ({len(raw)} bytes) para um grafico real"
    assert raw.startswith(b"\x89PNG\r\n\x1a\n"), "Cabecalho PNG invalido"
    assert raw[12:16] == b"IHDR", "Chunk IHDR ausente no PNG"
    width, height = struct.unpack(">II", raw[16:24])
    assert width >= 1000 and height >= 500, f"Dimensoes inesperadas do grafico: {width}x{height}"
    assert raw.endswith(b"IEND\xaeB`\x82"), "Chunk IEND final ausente ou truncado no PNG"

    img = mpimg.imread(png_path)
    assert img.ndim == 3 and img.shape[0] == height and img.shape[1] == width
    assert float(np.std(img[..., :3])) > 0.02, "Imagem PNG parece vazia/uniforme"
    return width, height


def test_shap_summary_png_valid(tmp_path):
    """C8: artifacts/shap_summary.png existe, e PNG valido nao-vazio e reproduzivel por interpretability.py."""
    shap_png = RAIZ / "artifacts" / "shap_summary.png"
    _validar_estrutura_png(shap_png)

    # Verifica geracao ponta a ponta por run_interpretability em diretorio temporario
    out_png = tmp_path / "shap_summary.png"
    out_md = tmp_path / "error_analysis.md"
    res = interpretability.run_interpretability(
        shap_summary_path=out_png,
        error_analysis_path=out_md,
    )
    _validar_estrutura_png(out_png)
    assert len(res["top_shap_features"]) == 10


def test_error_analysis_md_contents():
    """C9: artifacts/error_analysis.md contem TP/FP/TN/FN exatos em test, top 10 SHAP e perfis FP/FN."""
    md_path = RAIZ / "artifacts" / "error_analysis.md"
    assert md_path.exists(), "artifacts/error_analysis.md nao encontrado"
    conteudo = md_path.read_text(encoding="utf-8")
    assert len(conteudo.strip()) > 500

    # Calculo independente de ground-truth no split test
    pipeline = joblib.load(RAIZ / "artifacts" / "model.joblib")
    metadata = json.loads((RAIZ / "artifacts" / "model_metadata.json").read_text(encoding="utf-8"))
    schema = carregar_schema()
    X_test, y_test = carregar_split("test", schema)
    assert len(X_test) == 545

    threshold = float(metadata["decision_threshold"])
    y_proba = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)
    tn_gt, fp_gt, fn_gt, tp_gt = (int(x) for x in confusion_matrix(y_test, y_pred).ravel())
    assert tp_gt + fp_gt + tn_gt + fn_gt == len(X_test) == 545

    assert metadata["model_name"] in conteudo
    assert f"{threshold:.2f}" in conteudo

    # Extrai contagens TP, FP, TN, FN diretamente da tabela da matriz de confusao no Markdown
    m_tn = re.search(r"\*\*TN\s*=\s*(\d+)\*\*", conteudo)
    m_fp = re.search(r"\*\*FP\s*=\s*(\d+)\*\*", conteudo)
    m_fn = re.search(r"\*\*FN\s*=\s*(\d+)\*\*", conteudo)
    m_tp = re.search(r"\*\*TP\s*=\s*(\d+)\*\*", conteudo)
    assert all((m_tn, m_fp, m_fn, m_tp)), "Contagens explicitas TP/FP/TN/FN ausentes na matriz"

    tn_md, fp_md, fn_md, tp_md = (
        int(m_tn.group(1)),
        int(m_fp.group(1)),
        int(m_fn.group(1)),
        int(m_tp.group(1)),
    )
    assert (tp_md, fp_md, tn_md, fn_md) == (tp_gt, fp_gt, tn_gt, fn_gt)
    assert tp_md + fp_md + tn_md + fn_md == len(X_test)

    # Verifica tabela ranqueada de top 10 SHAP contra calculo SHAP independente
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    X_trans = np.asarray(prep.transform(X_test), dtype=float)
    fnames = [str(n) for n in prep.get_feature_names_out()]
    raw_sv = shap.TreeExplainer(clf).shap_values(X_trans)
    sv = raw_sv[1] if isinstance(raw_sv, list) else (raw_sv[:, :, 1] if raw_sv.ndim == 3 else raw_sv)
    gt_top10 = sorted(
        zip(fnames, np.abs(sv).mean(axis=0)),
        key=lambda item: (-float(item[1]), item[0]),
    )[:10]

    linhas_shap = re.findall(
        r"^\|\s*(\d+)\s*\|\s*`([^`]+)`\s*\|\s*`([0-9]+\.[0-9]+)`\s*\|",
        conteudo,
        flags=re.MULTILINE,
    )
    assert len(linhas_shap) >= 10, f"Esperado ao menos 10 features SHAP na tabela, obtido {len(linhas_shap)}"
    top10_md = linhas_shap[:10]
    assert [int(r[0]) for r in top10_md] == list(range(1, 11))

    valores_md = [float(r[2]) for r in top10_md]
    assert valores_md == sorted(valores_md, reverse=True), "Ranking SHAP deve ser nao-crescente"
    for (_, feat_md, val_md), (feat_gt, val_gt) in zip(top10_md, gt_top10):
        assert feat_md == feat_gt
        assert float(val_md) == pytest.approx(float(val_gt), abs=1e-3)

    # Verifica secoes e perfis representativos de Falsos Positivos e Falsos Negativos
    assert "Falsos Positivos" in conteudo
    assert "Falsos Negativos" in conteudo
    for feature_chave in (
        "cu_1st_approved",
        "cu_1st_grade",
        "tuition_fees_up_to_date",
        "age_at_enrollment",
    ):
        assert feature_chave in conteudo

    secao_fp = conteudo.split("## 5. Perfil de Falsos Positivos")[1].split("## 6. Perfil de Falsos Negativos")[0]
    secao_fn = conteudo.split("## 6. Perfil de Falsos Negativos")[1].split("## 7.")[0]

    probas_fp = [
        float(p)
        for p in re.findall(r"^\|\s*`\d+`\s*\|\s*`(0\.\d+|1\.0+)`\s*\|", secao_fp, flags=re.MULTILINE)
    ]
    probas_fn = [
        float(p)
        for p in re.findall(r"^\|\s*`\d+`\s*\|\s*`(0\.\d+|1\.0+)`\s*\|", secao_fn, flags=re.MULTILINE)
    ]
    if fp_gt > 0:
        assert len(probas_fp) >= min(3, fp_gt)
        assert all(p >= threshold - 1e-4 for p in probas_fp)
    if fn_gt > 0:
        assert len(probas_fn) >= min(3, fn_gt)
        assert all(p < threshold + 1e-4 for p in probas_fn)


def test_interpretability_missing_artifacts_raises(tmp_path):
    """Edge case: ausencia de model.joblib ou model_metadata.json orienta rodar train_champion."""
    with pytest.raises(FileNotFoundError) as exc_model:
        interpretability.run_interpretability(
            model_path=tmp_path / "model.joblib",
            metadata_path=RAIZ / "artifacts" / "model_metadata.json",
        )
    assert "uv run python -m src.modeling.train_champion" in str(exc_model.value)

    dummy_model = tmp_path / "model.joblib"
    dummy_model.write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError) as exc_meta:
        interpretability.run_interpretability(
            model_path=dummy_model,
            metadata_path=tmp_path / "model_metadata.json",
        )
    assert "uv run python -m src.modeling.train_champion" in str(exc_meta.value)


def test_calcular_valores_shap_suporta_rf_3d_e_linear_fallback():
    """Garante compatibilidade SHAP com RandomForest (saida 3D) e LogisticRegression (LinearExplainer)."""
    schema = carregar_schema()
    X_train, y_train = carregar_split("train", schema)
    X_sub, y_sub = X_train.head(100), y_train.head(100)
    X_eval = X_train.iloc[100:125]

    for family in ("random_forest", "logistic_regression"):
        _, pipe = train_champion._construir_pipeline_candidato(family, {}, schema)
        pipe.fit(X_sub, y_sub)
        sv, X_trans, fnames = interpretability.calcular_valores_shap(
            pipeline=pipe,
            X_eval=X_eval,
            X_background=X_sub,
        )
        assert sv.shape == (len(X_eval), len(fnames))
        assert X_trans.shape == sv.shape
        assert np.all(np.isfinite(sv))
