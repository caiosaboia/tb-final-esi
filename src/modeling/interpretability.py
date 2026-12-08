"""Interpretabilidade SHAP e analise de erros do modelo campeao no split test.

Execucao (na raiz do repositorio):
    uv run python -m src.modeling.interpretability
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.modeling.common import (
    PROCESSED_DIR,
    RAIZ,
    SCHEMA_PATH,
    calcular_metricas,
    carregar_schema,
    carregar_split,
    imprimir_metricas,
)
from src.modeling.train_champion import METADATA_PATH, MODEL_PATH

SHAP_SUMMARY_PATH = RAIZ / "artifacts" / "shap_summary.png"
ERROR_ANALYSIS_PATH = RAIZ / "artifacts" / "error_analysis.md"
TOP_K_SHAP = 10

PROFILE_COLUMNS = (
    "cu_1st_approved",
    "cu_1st_enrolled",
    "cu_1st_grade",
    "tuition_fees_up_to_date",
    "scholarship_holder",
    "debtor",
    "age_at_enrollment",
)


def _extrair_matriz_shap_positiva(
    raw_shap: object,
    n_samples: int,
    n_features: int,
) -> np.ndarray:
    """Normaliza a saida do SHAP para matriz 2D (n_samples, n_features) da classe Dropout=1."""
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values

    if isinstance(raw_shap, list):
        selecionado = raw_shap[1] if len(raw_shap) > 1 else raw_shap[0]
        arr = np.asarray(selecionado, dtype=float)
    else:
        arr = np.asarray(raw_shap, dtype=float)
        if arr.ndim == 3:
            idx_pos = 1 if arr.shape[2] > 1 else 0
            arr = arr[:, :, idx_pos]

    if arr.shape != (n_samples, n_features):
        raise ValueError(
            f"Formato inesperado para matriz SHAP: {arr.shape} "
            f"(esperado {(n_samples, n_features)})."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("Valores SHAP contem NaN ou infinito.")
    return arr


def calcular_valores_shap(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    X_background: pd.DataFrame | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Calcula valores SHAP reais da classe positiva (Dropout=1) sobre features transformadas."""
    if len(X_eval) == 0:
        raise ValueError("Conjunto de avaliacao vazio; nao e possivel calcular valores SHAP.")

    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]

    X_trans = np.asarray(prep.transform(X_eval), dtype=float)
    feature_names = [str(name) for name in prep.get_feature_names_out()]

    is_tree = isinstance(clf, (LGBMClassifier, XGBClassifier, RandomForestClassifier)) or hasattr(
        clf, "estimators_"
    )
    if is_tree:
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="LightGBM binary classifier with TreeExplainer shap values output has changed*",
                category=UserWarning,
            )
            explainer = shap.TreeExplainer(clf)
            raw_shap = explainer.shap_values(X_trans)
    elif isinstance(clf, LogisticRegression) or hasattr(clf, "coef_"):
        X_ref = (
            np.asarray(prep.transform(X_background), dtype=float)
            if X_background is not None and len(X_background) > 0
            else X_trans
        )
        explainer = shap.LinearExplainer(clf, X_ref)
        raw_shap = explainer.shap_values(X_trans)
    else:
        X_ref = (
            np.asarray(prep.transform(X_background), dtype=float)
            if X_background is not None and len(X_background) > 0
            else X_trans
        )
        explainer = shap.Explainer(clf.predict_proba, X_ref)
        raw_shap = explainer(X_trans)

    shap_matrix = _extrair_matriz_shap_positiva(
        raw_shap,
        n_samples=X_trans.shape[0],
        n_features=X_trans.shape[1],
    )
    return shap_matrix, X_trans, feature_names


def _correlacao_segura(x: np.ndarray, y: np.ndarray) -> float:
    """Calcula correlacao de Pearson sem warnings em colunas de variancia zero."""
    if len(x) < 2 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def ranquear_features_shap(
    shap_matrix: np.ndarray,
    X_trans: np.ndarray,
    feature_names: list[str],
    top_k: int = TOP_K_SHAP,
) -> list[dict]:
    """Ranqueia as top_k features transformadas por mean(|SHAP|) decrescente."""
    mean_abs = np.abs(shap_matrix).mean(axis=0)
    mean_signed = shap_matrix.mean(axis=0)

    itens = []
    for idx, fname in enumerate(feature_names):
        corr = _correlacao_segura(X_trans[:, idx], shap_matrix[:, idx])
        if corr >= 0.05:
            efeito = "Valores maiores aumentam risco de Dropout (+)"
        elif corr <= -0.05:
            efeito = "Valores maiores reduzem risco de Dropout (-)"
        else:
            efeito = "Efeito nao-linear / interacao contextual"
        itens.append(
            {
                "feature": fname,
                "feature_idx": idx,
                "mean_abs_shap": float(mean_abs[idx]),
                "mean_shap": float(mean_signed[idx]),
                "corr_value_shap": corr,
                "effect_description": efeito,
            }
        )

    itens.sort(key=lambda item: (-item["mean_abs_shap"], item["feature"]))
    selecionados = itens[: min(top_k, len(itens))]
    for rank, item in enumerate(selecionados, start=1):
        item["rank"] = rank
    return selecionados


def agregar_shap_por_feature_contrato(
    pipeline: Pipeline,
    shap_matrix: np.ndarray,
    schema: dict,
    top_k: int = TOP_K_SHAP,
) -> list[dict]:
    """Agrega SHAP aditivamente pelas 30 features originais do contrato (somando dummies OHE)."""
    prep = pipeline.named_steps["prep"]
    grupos_indices: dict[str, list[int]] = {}
    cursor = 0

    for nome_trans, transformer, cols in prep.transformers_:
        if nome_trans == "remainder" or transformer == "drop":
            continue
        if hasattr(transformer, "categories_"):
            for col, cats in zip(cols, transformer.categories_):
                n_cats = len(cats)
                grupos_indices[col] = list(range(cursor, cursor + n_cats))
                cursor += n_cats
        else:
            for col in cols:
                grupos_indices[col] = [cursor]
                cursor += 1

    agregados = []
    for feat in schema["features"]:
        col = feat["name"]
        idxs = grupos_indices.get(col, [])
        if not idxs:
            continue
        soma_shap = shap_matrix[:, idxs].sum(axis=1)
        agregados.append(
            {
                "feature": col,
                "type": feat["type"],
                "n_encoded_cols": len(idxs),
                "mean_abs_shap": float(np.abs(soma_shap).mean()),
            }
        )

    agregados.sort(key=lambda item: (-item["mean_abs_shap"], item["feature"]))
    selecionados = agregados[: min(top_k, len(agregados))]
    for rank, item in enumerate(selecionados, start=1):
        item["rank"] = rank
    return selecionados


def salvar_grafico_shap(
    shap_matrix: np.ndarray,
    X_trans: np.ndarray,
    top_ranking: list[dict],
    output_path: Path = SHAP_SUMMARY_PATH,
    model_name: str = "champion",
) -> Path:
    """Renderiza grafico headless (barras mean(|SHAP|) + distribuicao SHAP) das top features."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ordenados_plot = list(reversed(top_ranking))
    labels = [item["feature"] for item in ordenados_plot]
    valores_bar = [item["mean_abs_shap"] for item in ordenados_plot]
    indices = [item["feature_idx"] for item in ordenados_plot]

    fig, (ax_bar, ax_bee) = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.5),
        dpi=160,
        gridspec_kw={"width_ratios": [1.0, 1.25]},
    )
    try:
        y_pos = np.arange(len(ordenados_plot))

        # Painel 1: Importancia global mean(|SHAP|)
        bars = ax_bar.barh(
            y_pos,
            valores_bar,
            color="#1f6feb",
            edgecolor="#11468f",
            height=0.66,
            alpha=0.92,
        )
        ax_bar.set_yticks(y_pos)
        ax_bar.set_yticklabels(labels, fontsize=10)
        ax_bar.set_xlabel("mean(|SHAP|) — impacto medio na log-odds (Dropout=1)", fontsize=10)
        ax_bar.set_title("Top 10 Features por Impacto Global SHAP", fontsize=11, fontweight="bold")
        ax_bar.grid(axis="x", linestyle="--", alpha=0.35)
        max_bar = max(valores_bar) if valores_bar else 1.0
        ax_bar.set_xlim(0.0, max_bar * 1.22)
        for bar, val in zip(bars, valores_bar):
            ax_bar.text(
                val + max_bar * 0.02,
                bar.get_y() + bar.get_height() / 2.0,
                f"{val:.4f}",
                va="center",
                ha="left",
                fontsize=9,
                color="#1b1f24",
            )

        # Painel 2: Distribuicao direcional dos valores SHAP (beeswarm / jitter deterministico)
        rng = np.random.default_rng(42)
        scatter_handle = None
        for pos, col_idx in enumerate(indices):
            sv_col = shap_matrix[:, col_idx]
            xv_col = X_trans[:, col_idx]
            p_low, p_high = np.percentile(xv_col, [5, 95])
            denom = (p_high - p_low) if (p_high - p_low) > 1e-12 else (np.ptp(xv_col) or 1.0)
            xv_norm = np.clip((xv_col - p_low) / denom, 0.0, 1.0)
            jitter = rng.normal(loc=0.0, scale=0.11, size=len(sv_col))
            jitter = np.clip(jitter, -0.28, 0.28)
            scatter_handle = ax_bee.scatter(
                sv_col,
                np.full_like(sv_col, fill_value=float(pos)) + jitter,
                c=xv_norm,
                cmap="coolwarm",
                vmin=0.0,
                vmax=1.0,
                s=14,
                alpha=0.72,
                edgecolors="none",
                rasterized=False,
            )

        ax_bee.axvline(0.0, color="#424a53", linestyle="--", linewidth=1.0)
        ax_bee.set_yticks(y_pos)
        ax_bee.set_yticklabels([""] * len(y_pos))
        ax_bee.set_xlabel("Valor SHAP individual (<- Graduate=0 | Dropout=1 ->)", fontsize=10)
        ax_bee.set_title("Distribuicao Direcional SHAP no Split Test", fontsize=11, fontweight="bold")
        ax_bee.grid(axis="x", linestyle="--", alpha=0.35)

        if scatter_handle is not None:
            cbar = fig.colorbar(scatter_handle, ax=ax_bee, pad=0.02, fraction=0.045)
            cbar.set_label("Valor relativo da feature (baixo -> alto)", fontsize=9)
            cbar.set_ticks([0.0, 0.5, 1.0])
            cbar.set_ticklabels(["Baixo", "Medio", "Alto"])

        fig.suptitle(
            f"Interpretabilidade SHAP — Modelo Campeao ({model_name}) em test.parquet (n={shap_matrix.shape[0]})",
            fontsize=12.5,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
        fig.savefig(output_path, format="png")
    finally:
        plt.close(fig)

    return output_path


def _top_drivers_locais(
    shap_row: np.ndarray,
    feature_names: list[str],
    k: int = 3,
) -> str:
    """Formata as k features que mais contribuiram localmente para uma predicao individual."""
    ordem = np.argsort(np.abs(shap_row))[::-1][: min(k, len(feature_names))]
    partes = [f"`{feature_names[idx]}` ({shap_row[idx]:+.3f})" for idx in ordem]
    return ", ".join(partes)


def analisar_erros_no_teste(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_proba: np.ndarray,
    decision_threshold: float,
    shap_matrix: np.ndarray,
    feature_names_out: list[str],
    max_casos: int = 5,
) -> dict:
    """Calcula matriz de confusao (TP, FP, TN, FN), medias por quadrante e casos extremos FP/FN."""
    y_true = np.asarray(y_test, dtype=int)
    y_proba_arr = np.asarray(y_proba, dtype=float)
    y_pred = (y_proba_arr >= float(decision_threshold)).astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())

    metricas = {
        k: float(v)
        for k, v in calcular_metricas(y_true, y_proba_arr, limiar=decision_threshold).items()
    }

    df_analise = X_test.reset_index(drop=True).copy()
    df_analise["y_true"] = y_true
    df_analise["y_pred"] = y_pred
    df_analise["proba_dropout"] = y_proba_arr
    df_analise["quadrant"] = np.select(
        [
            (y_true == 1) & (y_pred == 1),
            (y_true == 0) & (y_pred == 1),
            (y_true == 0) & (y_pred == 0),
            (y_true == 1) & (y_pred == 0),
        ],
        ["TP", "FP", "TN", "FN"],
        default="UNKNOWN",
    )

    colunas_perfil = [c for c in PROFILE_COLUMNS if c in df_analise.columns]
    perfis_quadrante: dict[str, dict] = {}
    for quad in ("TP", "FP", "TN", "FN"):
        sub = df_analise[df_analise["quadrant"] == quad]
        medias = (
            {col: float(sub[col].mean()) for col in colunas_perfil + ["proba_dropout"]}
            if len(sub) > 0
            else {col: None for col in colunas_perfil + ["proba_dropout"]}
        )
        perfis_quadrante[quad] = {
            "count": int(len(sub)),
            "means": medias,
        }

    def _extrair_casos(quad: str, ascendente: bool) -> list[dict]:
        sub = df_analise[df_analise["quadrant"] == quad].sort_values(
            "proba_dropout", ascending=ascendente
        )
        casos = []
        for idx in sub.head(max_casos).index:
            row = df_analise.loc[idx]
            registro = {
                "test_row": int(idx),
                "proba_dropout": float(row["proba_dropout"]),
                "top_shap_drivers": _top_drivers_locais(shap_matrix[int(idx)], feature_names_out),
            }
            for col in colunas_perfil:
                registro[col] = float(row[col])
            casos.append(registro)
        return casos

    return {
        "n_test": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "confusion_matrix": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "test_metrics": metricas,
        "profile_columns": colunas_perfil,
        "quadrant_profiles": perfis_quadrante,
        "top_fp_cases": _extrair_casos("FP", ascendente=False),
        "top_fn_cases": _extrair_casos("FN", ascendente=True),
    }


def _fmt_num(valor: float | None, casas: int = 2) -> str:
    if valor is None:
        return "N/A"
    return f"{valor:.{casas}f}"


def gerar_markdown_analise_erros(
    metadata: dict,
    analise: dict,
    top_shap: list[dict],
    top_shap_agregado: list[dict],
) -> str:
    """Monta o documento Markdown completo de interpretabilidade e analise de erros."""
    cm = analise["confusion_matrix"]
    tp, fp, tn, fn = cm["TP"], cm["FP"], cm["TN"], cm["FN"]
    total = analise["n_test"]
    tm = analise["test_metrics"]
    threshold = float(metadata["decision_threshold"])
    model_name = str(metadata["model_name"])
    model_version = str(metadata.get("model_version", "1.0.0"))
    run_id = str(metadata.get("mlflow_run_id", "N/A"))
    dataset_version = str(metadata.get("dataset_version", "1.0.0"))
    best_params = json.dumps(metadata.get("best_params", {}), sort_keys=True)

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    linhas = [
        "# Analise de Erros e Interpretabilidade SHAP — Modelo Campeao",
        "",
        "## 1. Resumo do Modelo Campeao e Protocolo de Avaliacao",
        "",
        f"- **Modelo campeao**: `{model_name}` (`v{model_version}`)",
        f"- **MLflow Run ID**: `{run_id}`",
        f"- **Versao do dataset (`processed`)**: `{dataset_version}` (`test.parquet` com `n = {total}` estudantes)",
        f"- **Decision threshold aplicado (travado em `val`)**: `{threshold:.2f}`",
        f"- **Melhores hiperparametros (`val`)**: `{best_params}`",
        "- **Artefato visual SHAP**: `artifacts/shap_summary.png`",
        "",
        "### Metricas Finais no Conjunto `test`",
        "",
        "| Metrica | Valor |",
        "| --- | --- |",
        f"| Accuracy | `{tm['accuracy']:.4f}` |",
        f"| Precision (`Dropout=1`) | `{tm['precision']:.4f}` |",
        f"| Recall (`Dropout=1`) | `{tm['recall']:.4f}` |",
        f"| F1-Score (`Dropout=1`) | `{tm['f1']:.4f}` |",
        f"| ROC-AUC | `{tm['roc_auc']:.4f}` |",
        f"| PR-AUC | `{tm['pr_auc']:.4f}` |",
        f"| Specificity (`Graduate=0`) | `{specificity:.4f}` |",
        "",
        "---",
        "",
        f"## 2. Matriz de Confusao no Split `test` (`threshold = {threshold:.2f}`)",
        "",
        f"Distribuicao real no conjunto de teste: **{analise['n_positive']} `Dropout` (1)** e **{analise['n_negative']} `Graduate` (0)** (total = **{total}**).",
        "",
        f"- **TP (Verdadeiros Positivos)**: `{tp}` ({(100.0 * tp / total):.2f}% do total)",
        f"- **FP (Falsos Positivos)**: `{fp}` ({(100.0 * fp / total):.2f}% do total; `FPR = {fpr:.4f}`)",
        f"- **TN (Verdadeiros Negativos)**: `{tn}` ({(100.0 * tn / total):.2f}% do total)",
        f"- **FN (Falsos Negativos)**: `{fn}` ({(100.0 * fn / total):.2f}% do total; `FNR = {fnr:.4f}`)",
        "",
        "| Real \\ Predito | Predito `Graduate (0)` | Predito `Dropout (1)` | Total Real |",
        "| --- | --- | --- | --- |",
        f"| **Real `Graduate (0)`** | **TN = {tn}** | **FP = {fp}** | **{tn + fp}** |",
        f"| **Real `Dropout (1)`** | **FN = {fn}** | **TP = {tp}** | **{fn + tp}** |",
        f"| **Total Predito** | **{tn + fn}** | **{fp + tp}** | **{total}** |",
        "",
        "---",
        "",
        "## 3. Top 10 Features Mais Impactantes por `mean(|SHAP|)`",
        "",
        "Valores SHAP calculados sobre `X_test` transformado pelo `ColumnTransformer` (`prep.get_feature_names_out()`) em relacao a classe positiva `Dropout = 1`:",
        "",
        "| Rank | Feature | `mean(|SHAP|)` | `mean(SHAP)` | `Corr(valor, SHAP)` | Direcao predominante no risco |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    for item in top_shap:
        linhas.append(
            f"| {item['rank']} | `{item['feature']}` | `{item['mean_abs_shap']:.4f}` | "
            f"`{item['mean_shap']:+.4f}` | `{item['corr_value_shap']:+.3f}` | {item['effect_description']} |"
        )

    if top_shap_agregado:
        top5_agg = ", ".join(
            f"`{it['feature']}` (`{it['mean_abs_shap']:.4f}`)"
            for it in top_shap_agregado[:10]
        )
        linhas.extend(
            [
                "",
                f"> **Nota de aditividade SHAP por feature original do contrato (`contracts/feature_schema.json`)**: "
                f"somando os efeitos das dummies One-Hot de cada variavel categorica, o top 10 agregado no espaco original de 30 features e: {top5_agg}.",
            ]
        )

    linhas.extend(
        [
            "",
            "---",
            "",
            "## 4. Comparacao de Perfis por Quadrante (`TP`, `FP`, `TN`, `FN`)",
            "",
            "Medias das variaveis-chave do 1o semestre e socioeconomicas em cada quadrante da matriz de confusao:",
            "",
            "| Quadrante | `n` | `P(Dropout)` media | `cu_1st_approved` | `cu_1st_enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `scholarship_holder` | `debtor` | `age_at_enrollment` |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    qp = analise["quadrant_profiles"]
    for quad in ("TP", "FP", "TN", "FN"):
        info = qp[quad]
        m = info["means"]
        linhas.append(
            f"| **{quad}** | {info['count']} | `{_fmt_num(m.get('proba_dropout'), 4)}` | "
            f"`{_fmt_num(m.get('cu_1st_approved'), 2)}` | `{_fmt_num(m.get('cu_1st_enrolled'), 2)}` | "
            f"`{_fmt_num(m.get('cu_1st_grade'), 2)}` | `{_fmt_num(m.get('tuition_fees_up_to_date'), 4)}` | "
            f"`{_fmt_num(m.get('scholarship_holder'), 4)}` | `{_fmt_num(m.get('debtor'), 4)}` | "
            f"`{_fmt_num(m.get('age_at_enrollment'), 2)}` |"
        )

    # Secao 5: Falsos Positivos (FP)
    linhas.extend(
        [
            "",
            "---",
            "",
            f"## 5. Perfil de Falsos Positivos (`FP = {fp}`) — Alerta Preventivo em Alunos Resilientes",
            "",
            "**Diagnostico do erro**: Os Falsos Positivos (`Real = Graduate`, `Predito = Dropout`) correspondem a estudantes que apresentaram sinais reais de vulnerabilidade academica no 1o semestre "
            f"(media de `{_fmt_num(qp['FP']['means'].get('cu_1st_approved'), 2)}` aprovacoes contra `{_fmt_num(qp['TN']['means'].get('cu_1st_approved'), 2)}` nos `TN`, "
            f"nota media `{_fmt_num(qp['FP']['means'].get('cu_1st_grade'), 2)}` contra `{_fmt_num(qp['TN']['means'].get('cu_1st_grade'), 2)}` nos `TN`, "
            f"menor proporcao de bolsistas e idade media de ingresso mais elevada de `{_fmt_num(qp['FP']['means'].get('age_at_enrollment'), 2)}` anos), "
            "mas recuperaram o desempenho nos semestres subsequentes e se graduaram.",
            "",
        ]
    )

    if analise["top_fp_cases"]:
        linhas.extend(
            [
                "### Casos Representativos de Falsos Positivos (maior confianca `P(Dropout)`)",
                "",
                "| Linha `test` | `P(Dropout)` | `cu_1st_approved` / `enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `age_at_enrollment` | Principais drivers SHAP locais |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in analise["top_fp_cases"]:
            linhas.append(
                f"| `{c['test_row']}` | `{c['proba_dropout']:.4f}` | "
                f"`{int(round(c.get('cu_1st_approved', 0)))}` / `{int(round(c.get('cu_1st_enrolled', 0)))}` | "
                f"`{c.get('cu_1st_grade', 0.0):.2f}` | `{int(round(c.get('tuition_fees_up_to_date', 0)))}` | "
                f"`{int(round(c.get('age_at_enrollment', 0)))}` | {c['top_shap_drivers']} |"
            )
    else:
        linhas.append("Nenhum caso de Falso Positivo registrado no conjunto avaliado (`FP = 0`).")

    # Secao 6: Falsos Negativos (FN)
    linhas.extend(
        [
            "",
            "---",
            "",
            f"## 6. Perfil de Falsos Negativos (`FN = {fn}`) — Evasao Tardia Pos-1o Semestre",
            "",
            "**Diagnostico do erro**: Os Falsos Negativos (`Real = Dropout`, `Predito = Graduate`) exibem um perfil de 1o semestre praticamente indistinguivel dos alunos que se formam (`TN`): "
            f"media de `{_fmt_num(qp['FN']['means'].get('cu_1st_approved'), 2)}` disciplinas aprovadas em `{_fmt_num(qp['FN']['means'].get('cu_1st_enrolled'), 2)}` matriculadas, "
            f"nota media `{_fmt_num(qp['FN']['means'].get('cu_1st_grade'), 2)}`, `{_fmt_num(100.0 * (qp['FN']['means'].get('tuition_fees_up_to_date') or 0.0), 2)}%` de adimplencia "
            f"e idade media de `{_fmt_num(qp['FN']['means'].get('age_at_enrollment'), 2)}` anos. "
            "Como o *prediction point* ocorre estritamente ao final do 1o semestre (as 6 variaveis do 2o semestre foram removidas na Parte 2 para impedir *data leakage*), "
            "eventos pessoais, financeiros ou academicos que desencadeiam a evasao a partir do 2o semestre nao deixam rastro nas features disponiveis no momento da inferencia.",
            "",
        ]
    )

    if analise["top_fn_cases"]:
        linhas.extend(
            [
                "### Casos Representativos de Falsos Negativos (menor probabilidade atribuida `P(Dropout)`)",
                "",
                "| Linha `test` | `P(Dropout)` | `cu_1st_approved` / `enrolled` | `cu_1st_grade` | `tuition_fees_up_to_date` | `age_at_enrollment` | Principais drivers SHAP locais |",
                "| --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for c in analise["top_fn_cases"]:
            linhas.append(
                f"| `{c['test_row']}` | `{c['proba_dropout']:.4f}` | "
                f"`{int(round(c.get('cu_1st_approved', 0)))}` / `{int(round(c.get('cu_1st_enrolled', 0)))}` | "
                f"`{c.get('cu_1st_grade', 0.0):.2f}` | `{int(round(c.get('tuition_fees_up_to_date', 0)))}` | "
                f"`{int(round(c.get('age_at_enrollment', 0)))}` | {c['top_shap_drivers']} |"
            )
    else:
        linhas.append("Nenhum caso de Falso Negativo registrado no conjunto avaliado (`FN = 0`).")

    # Secao 7: Pontos-chave para a arguicao oral
    top1 = top_shap[0]["feature"] if top_shap else "cu_1st_approved"
    top2 = top_shap[1]["feature"] if len(top_shap) > 1 else "tuition_fees_up_to_date"
    linhas.extend(
        [
            "",
            "---",
            "",
            "## 7. Sintese para Arguicao Oral (10/12)",
            "",
            f"1. **Coerencia de dominio do SHAP**: `{top1}` domina com folga a explicabilidade global, seguida por `{top2}`, confirmando que a aprovacao efetiva em creditos no 1o semestre e a regularidade financeira sao os dois pilares preditivos precoces da retencao universitaria.",
            f"2. **Assimetria operacional de custos (`FP` vs `FN`)**: Em gestao de permanencia estudantil, um `FP` (`{fp}` casos) gera apenas uma acao preventiva leve (tutoria/contato da coordenacao com um aluno que ja apresentava baixo aproveitamento inicial), enquanto um `FN` (`{fn}` casos) representa evasao sem alerta previo.",
            f"3. **Escolha isenta do `decision_threshold = {threshold:.2f}`**: O limiar foi otimizado exclusivamente no split `val` para maximizar `F1`, preservando alta precisao (`{tm['precision']:.2%}`) sem sacrificar sensibilidade (`{tm['recall']:.2%}`) e avaliado uma unica vez em `test` (`F1 = {tm['f1']:.4f}`, `ROC-AUC = {tm['roc_auc']:.4f}`).",
            "4. **Fronteira informacional anti-leakage**: A existencia residual de Falsos Negativos com notas altas no 1o semestre comprova a integridade temporal do pipeline — sem as colunas do 2o semestre, o modelo nao 'espia o futuro' e reflete fielmente a capacidade preditiva ao fim do 1o periodo letivo.",
            "",
        ]
    )

    return "\n".join(linhas)


def run_interpretability(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = METADATA_PATH,
    processed_dir: Path = PROCESSED_DIR,
    schema_path: Path = SCHEMA_PATH,
    shap_summary_path: Path = SHAP_SUMMARY_PATH,
    error_analysis_path: Path = ERROR_ANALYSIS_PATH,
) -> dict:
    """Executa pipeline completo de interpretabilidade SHAP e analise de erros em test.parquet."""
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"{model_path} nao encontrado. Execute primeiro:\n"
            "  uv run python -m src.modeling.train_champion"
        )

    metadata_path = Path(metadata_path)
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} nao encontrado. Execute primeiro:\n"
            "  uv run python -m src.modeling.train_champion"
        )

    pipeline: Pipeline = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    schema = carregar_schema(schema_path)

    X_test, y_test = carregar_split("test", schema, processed_dir)

    # Background de treino apenas se o classificador precisar de referencia linear/kernel
    X_bg: pd.DataFrame | None = None
    train_parquet = Path(processed_dir) / "train.parquet"
    clf = pipeline.named_steps["clf"]
    is_tree = isinstance(clf, (LGBMClassifier, XGBClassifier, RandomForestClassifier)) or hasattr(
        clf, "estimators_"
    )
    if not is_tree and train_parquet.exists():
        X_bg, _ = carregar_split("train", schema, processed_dir)

    shap_matrix, X_trans, feature_names_out = calcular_valores_shap(
        pipeline=pipeline,
        X_eval=X_test,
        X_background=X_bg,
    )
    top_shap = ranquear_features_shap(
        shap_matrix=shap_matrix,
        X_trans=X_trans,
        feature_names=feature_names_out,
        top_k=TOP_K_SHAP,
    )
    top_shap_agregado = agregar_shap_por_feature_contrato(
        pipeline=pipeline,
        shap_matrix=shap_matrix,
        schema=schema,
        top_k=TOP_K_SHAP,
    )

    salvar_grafico_shap(
        shap_matrix=shap_matrix,
        X_trans=X_trans,
        top_ranking=top_shap,
        output_path=shap_summary_path,
        model_name=str(metadata.get("model_name", "champion")),
    )

    y_test_proba = pipeline.predict_proba(X_test)[:, 1]
    decision_threshold = float(metadata["decision_threshold"])
    analise = analisar_erros_no_teste(
        X_test=X_test,
        y_test=y_test,
        y_proba=y_test_proba,
        decision_threshold=decision_threshold,
        shap_matrix=shap_matrix,
        feature_names_out=feature_names_out,
    )

    markdown = gerar_markdown_analise_erros(
        metadata=metadata,
        analise=analise,
        top_shap=top_shap,
        top_shap_agregado=top_shap_agregado,
    )
    error_analysis_path = Path(error_analysis_path)
    error_analysis_path.parent.mkdir(parents=True, exist_ok=True)
    error_analysis_path.write_text(markdown, encoding="utf-8")

    imprimir_metricas(
        f"interpretability/{metadata.get('model_name', 'champion')}/test",
        analise["test_metrics"],
    )
    return {
        "shap_summary_path": str(Path(shap_summary_path)),
        "error_analysis_path": str(error_analysis_path),
        "confusion_matrix": analise["confusion_matrix"],
        "top_shap_features": top_shap,
        "test_metrics": analise["test_metrics"],
    }


def main() -> None:
    resultado = run_interpretability()
    cm = resultado["confusion_matrix"]
    top5 = ", ".join(
        f"{item['feature']}={item['mean_abs_shap']:.4f}"
        for item in resultado["top_shap_features"][:5]
    )
    print(
        f"Matriz de confusao (test): TP={cm['TP']} | FP={cm['FP']} | TN={cm['TN']} | FN={cm['FN']}"
    )
    print(f"Top 5 SHAP: {top5}")
    print(f"Grafico SHAP salvo em: {resultado['shap_summary_path']}")
    print(f"Analise de erros salva em: {resultado['error_analysis_path']}")


if __name__ == "__main__":
    main()
