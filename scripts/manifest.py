"""Gera o manifesto da camada raw (data/manifests/raw_v1.0.0.json)."""

import csv
import hashlib
import json
from datetime import date
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CSV = RAIZ / "data" / "raw" / "data.csv"
SAIDA = RAIZ / "data" / "manifests" / "raw_v1.0.0.json"


def main() -> None:
    """Gera o manifesto SHA-256 da camada raw em data/manifests/raw_v1.0.0.json."""
    with CSV.open(encoding="utf-8-sig", newline="") as arquivo:
        linhas = list(csv.reader(arquivo))

    manifesto = {
        "versao": "v1.0.0",
        "origem": "https://archive.ics.uci.edu/static/public/697/data.csv",
        "data_coleta": date.fromtimestamp(CSV.stat().st_mtime).isoformat(),
        "filtros": "nenhum (dado bruto completo)",
        "linhas": len(linhas) - 1,
        "colunas": len(linhas[0]),
        "sha256": hashlib.sha256(CSV.read_bytes()).hexdigest(),
    }

    SAIDA.parent.mkdir(parents=True, exist_ok=True)
    SAIDA.write_text(json.dumps(manifesto, indent=2, ensure_ascii=False), encoding="utf-8")
    print(SAIDA.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()