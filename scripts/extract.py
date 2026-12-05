"""Baixa a base UCI 697 (evasao academica) para data/raw/, sem alterar o conteudo."""

from pathlib import Path
from urllib.request import urlopen

URL = "https://archive.ics.uci.edu/static/public/697/data.csv"
RAIZ_REPOSITORIO = Path(__file__).resolve().parent.parent
DESTINO = RAIZ_REPOSITORIO / "data" / "raw" / "data.csv"


def main():
    DESTINO.parent.mkdir(parents=True, exist_ok=True)

    with urlopen(URL, timeout=60) as resposta:
        conteudo = resposta.read()
    DESTINO.write_bytes(conteudo)

    linhas = conteudo.decode("utf-8-sig").splitlines()
    cabecalho = linhas[0]
    separador = ";" if ";" in cabecalho else ","

    print(f"Arquivo salvo em: {DESTINO}")
    print(f"Linhas de dados: {len(linhas) - 1}")
    print(f"Colunas: {len(cabecalho.split(separador))}")
    print(f"Cabecalho: {cabecalho}")


if __name__ == "__main__":
    main()
