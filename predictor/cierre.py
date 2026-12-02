"""Cuotas de cierre (opcional): Pinnacle y Bet365 al inicio del partido.

La base de xgabora trae solo la cuota pre-cierre de Bet365 y la máxima. Las
cuotas de cierre están en los CSV originales de football-data.co.uk, que se
descargan con ``scripts/01b_descargar_cierre.py``. Si esos archivos existen en
``data/raw/football_data``, el ETL los une y habilita el CLV y la vara de
mercado de Pinnacle; si no, la vara es Bet365 pre-cierre con Shin.
"""
from __future__ import annotations

import pandas as pd

from . import config

CARPETA = config.CRUDOS / "football_data"
COLS = {
    "PSH": "ps_l", "PSD": "ps_e", "PSA": "ps_v",
    "PSCH": "psc_l", "PSCD": "psc_e", "PSCA": "psc_v",
    "B365CH": "b365c_l", "B365CD": "b365c_e", "B365CA": "b365c_v",
    "AvgH": "avg_l", "AvgD": "avg_e", "AvgA": "avg_v",
    "AvgCH": "avgc_l", "AvgCD": "avgc_e", "AvgCA": "avgc_v",
}


def url(temporada: int, liga: str) -> str:
    yy = f"{temporada % 100:02d}{(temporada + 1) % 100:02d}"
    return f"https://www.football-data.co.uk/mmz4281/{yy}/{liga}.csv"


def leer_cierre() -> pd.DataFrame | None:
    archivos = sorted(CARPETA.glob("*.csv"))
    if not archivos:
        return None
    partes = []
    for a in archivos:
        d = pd.read_csv(a, encoding="latin-1", on_bad_lines="skip")
        if "Div" not in d.columns:
            continue
        d = d.rename(columns={"Div": "liga", "HomeTeam": "local", "AwayTeam": "visita"})
        d["fecha"] = pd.to_datetime(d["Date"], dayfirst=True, errors="coerce")
        keep = ["liga", "fecha", "local", "visita"] + [c for c in COLS if c in d.columns]
        partes.append(d[keep].rename(columns=COLS))
    cierre = pd.concat(partes, ignore_index=True).dropna(subset=["fecha"])
    # Nombres distintos entre fuentes: mapa opcional en data/manual
    mapa = config.MANUAL / "nombres_football_data.csv"
    if mapa.exists():
        m = pd.read_csv(mapa).set_index("football_data")["xgabora"].to_dict()
        cierre["local"] = cierre["local"].replace(m)
        cierre["visita"] = cierre["visita"].replace(m)
    return cierre.drop_duplicates(["liga", "fecha", "local", "visita"])
