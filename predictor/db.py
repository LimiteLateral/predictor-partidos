"""Acceso a la base analítica DuckDB (data/predictor.duckdb)."""
from __future__ import annotations

import duckdb
import pandas as pd

from . import config


def conectar(solo_lectura: bool = False):
    config.DATOS.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(config.DB_PATH), read_only=solo_lectura)


def escribir(nombre: str, df: pd.DataFrame, modo: str = "reemplazar", llave: list[str] | None = None):
    """Escribe una tabla. modo='reemplazar' la recrea; modo='anexar' borra las filas con la misma llave y anexa."""
    con = conectar()
    try:
        con.register("_df", df)
        existe = con.execute(
            "select count(*) from information_schema.tables where table_name = ?", [nombre]
        ).fetchone()[0]
        if modo == "reemplazar" or not existe:
            con.execute(f"create or replace table {nombre} as select * from _df")
        else:
            if llave:
                cond = " and ".join(f"t.{c} = d.{c}" for c in llave)
                con.execute(f"delete from {nombre} t using (select distinct {', '.join(llave)} from _df) d where {cond}")
            con.execute(f"insert into {nombre} by name select * from _df")
    finally:
        con.close()


def leer(sql: str, params=None) -> pd.DataFrame:
    con = conectar(solo_lectura=True)
    try:
        return con.execute(sql, params or []).df()
    finally:
        con.close()


def partidos() -> pd.DataFrame:
    return leer("select * from partidos order by partido_id")


def guardar_pronosticos(modelo: str, df: pd.DataFrame):
    """Guarda (reemplaza) los pronósticos de un modelo en la tabla ``pronosticos``."""
    out = df.copy()
    for c in ("lambda_l", "lambda_v"):
        if c not in out:
            out[c] = float("nan")
    out = out[["partido_id", "p_l", "p_e", "p_v", "lambda_l", "lambda_v"]].astype(
        {"partido_id": "int64", "p_l": "float64", "p_e": "float64", "p_v": "float64",
         "lambda_l": "float64", "lambda_v": "float64"})
    out.insert(0, "modelo", modelo)
    escribir("pronosticos", out, modo="anexar", llave=["modelo"])


def pronosticos(modelos: list[str] | None = None) -> pd.DataFrame:
    if modelos:
        marcas = ", ".join("?" for _ in modelos)
        return leer(f"select * from pronosticos where modelo in ({marcas})", modelos)
    return leer("select * from pronosticos")
