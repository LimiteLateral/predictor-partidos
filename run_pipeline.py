"""Ejecuta los notebooks del pipeline en orden y guarda sus resultados.

Uso:
    python run_pipeline.py            # todos los notebooks
    python run_pipeline.py 04 06      # solo los que empiezan con esos números
"""
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

RAIZ = Path(__file__).resolve().parent
CARPETA = RAIZ / "notebooks"


def ejecutar(ruta: Path):
    nb = nbformat.read(ruta, as_version=4)
    t0 = time.time()
    NotebookClient(nb, timeout=7200, kernel_name="python3", resources={"metadata": {"path": str(CARPETA)}}).execute()
    nbformat.write(nb, ruta)
    print(f"{ruta.name}: {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    filtros = sys.argv[1:]
    for ruta in sorted(CARPETA.glob("[0-9][0-9]_*.ipynb")):
        if not filtros or any(ruta.name.startswith(f) for f in filtros):
            ejecutar(ruta)
