#Baseline da Parte 3: Regressao Logistica com pre-processamento no Pipeline.

#Execucao (na raiz do repositorio):
 #python -m src.modeling.baseline

#Ainda SEM MLflow: so treina no `train`, avalia em `train` e `val` e imprime.
#O split `test` fica reservado para a avaliacao final do modelo campeao.

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.modeling.common import (
    calcular_metricas,
    carregar_schema,
    carregar_split,
    construir_preprocessador,
    imprimir_metricas,
)

SEED = 42  #mesma semente do params.yaml


def construir_baseline(schema: dict) -> Pipeline:
    return Pipeline(
        steps=[
            ("prep", construir_preprocessador(schema)),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",  #~39% Dropout: leve desbalanceamento
                    random_state=SEED,
                ),
            ),
        ]
    )


def main() -> None:
    schema = carregar_schema()
    X_train, y_train = carregar_split("train", schema)
    X_val, y_val = carregar_split("val", schema)

    modelo = construir_baseline(schema)
    modelo.fit(X_train, y_train)

    for nome, (X, y) in (("train", (X_train, y_train)), ("val", (X_val, y_val))):
        proba = modelo.predict_proba(X)[:, 1]
        imprimir_metricas(f"baseline/{nome}", calcular_metricas(y, proba))


if __name__ == "__main__":
    main()
