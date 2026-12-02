"""ETL: de la base cruda a una tabla de partidos limpia y validada.

Pasos
1. Lee la copia cruda de Matches.csv (football-data.co.uk vía xgabora).
2. Filtra las 5 grandes ligas y asigna la temporada con una regla explícita.
3. Aplica correcciones manuales documentadas (partidos faltantes).
4. Crea identificadores de equipo y marca a los ascendidos.
5. Asigna la ventana de decisión de cada partido (ver ``ventana_de_decision``).
6. Valida conteos, llaves y rangos, y deja un informe.
"""
from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd

from . import config

COLUMNAS = {
    "Division": "liga",
    "MatchDate": "fecha",
    "MatchTime": "hora",
    "HomeTeam": "local",
    "AwayTeam": "visita",
    "FTHome": "goles_local",
    "FTAway": "goles_visita",
    "FTResult": "resultado",
    "HTHome": "goles_local_ht",
    "HTAway": "goles_visita_ht",
    "HomeShots": "tiros_local",
    "AwayShots": "tiros_visita",
    "HomeTarget": "arco_local",
    "AwayTarget": "arco_visita",
    "HomeRed": "rojas_local",
    "AwayRed": "rojas_visita",
    "OddHome": "b365_l",
    "OddDraw": "b365_e",
    "OddAway": "b365_v",
    "MaxHome": "max_l",
    "MaxDraw": "max_e",
    "MaxAway": "max_v",
}


def temporada(fecha: pd.Timestamp) -> int:
    """Año de inicio de la temporada.

    Regla: el corte es el 1 de julio, salvo en 2020, cuando las ligas
    terminaron 2019/20 en julio y agosto por el COVID; ese año el corte es el
    10 de agosto (Ligue 1 2020/21 empezó el 21 de agosto).
    """
    corte = pd.Timestamp(fecha.year, 8, 10) if fecha.year == 2020 else pd.Timestamp(fecha.year, 7, 1)
    return fecha.year if fecha >= corte else fecha.year - 1


def ventana_de_decision(fecha: pd.Timestamp) -> pd.Timestamp:
    """Inicio de la ventana de decisión a la que pertenece un partido.

    football-data registra la cuota pre-cierre el viernes en la tarde para la
    fecha del fin de semana y el martes en la tarde para la de mitad de semana.
    Por eso los partidos de viernes a lunes se deciden el viernes y los de
    martes a jueves, el martes. Todo pronóstico de una ventana usa solo
    resultados de ventanas anteriores.
    """
    d = fecha.weekday()  # lunes = 0
    if d in (4, 5, 6):          # viernes, sábado, domingo
        return fecha - pd.Timedelta(days=d - 4)
    if d == 0:                  # lunes -> viernes anterior
        return fecha - pd.Timedelta(days=3)
    return fecha - pd.Timedelta(days=d - 1)  # martes, miércoles, jueves -> martes


def sha256(ruta) -> str:
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def leer_crudo(ruta=None) -> pd.DataFrame:
    ruta = ruta or (config.CRUDOS / "Matches.csv")
    crudo = pd.read_csv(ruta, low_memory=False)
    df = crudo[crudo["Division"].isin(config.LIGAS)].rename(columns=COLUMNAS)
    df = df[list(COLUMNAS.values())].copy()
    df["fecha"] = pd.to_datetime(df["fecha"])
    df["fuente"] = "xgabora/football-data"
    return df


def homologar_nombres(df: pd.DataFrame) -> pd.DataFrame:
    """Unifica variantes de un mismo club con ``data/manual/nombres_equipos.csv``.

    La base cruda cambia el nombre de dos clubes a mitad de 2024/25
    (MGladbach -> M'gladbach y Nottm Forest -> Nott'm Forest); sin esta tabla,
    cada club quedaría partido en dos equipos con historias separadas.
    """
    ruta = config.MANUAL / "nombres_equipos.csv"
    if not ruta.exists():
        return df
    mapa = pd.read_csv(ruta, comment="#").set_index("variante")["canonico"].to_dict()
    df = df.copy()
    df["local"] = df["local"].replace(mapa)
    df["visita"] = df["visita"].replace(mapa)
    return df


def aplicar_correcciones(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega partidos faltantes desde ``data/manual/correcciones_partidos.csv``."""
    ruta = config.MANUAL / "correcciones_partidos.csv"
    if not ruta.exists():
        return df
    corr = pd.read_csv(ruta, comment="#")
    corr["fecha"] = pd.to_datetime(corr["fecha"])
    llave = ["liga", "fecha", "local", "visita"]
    nuevas = corr.merge(df[llave], on=llave, how="left", indicator=True)
    nuevas = nuevas[nuevas["_merge"] == "left_only"].drop(columns="_merge")
    if len(nuevas):
        nuevas = nuevas.assign(fuente="correccion manual: " + nuevas["fuente_url"]).drop(columns="fuente_url")
        df = pd.concat([df, nuevas], ignore_index=True)
    return df


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["temporada"] = df["fecha"].apply(temporada)
    df = df[(df["temporada"] >= config.TEMP_INICIO) & (df["temporada"] <= config.TEMP_VIVO)]
    df["ventana_inicio"] = df["fecha"].apply(ventana_de_decision)
    df = df.sort_values(["fecha", "liga", "local"]).reset_index(drop=True)
    df["partido_id"] = np.arange(len(df), dtype=np.int64)
    ventanas = np.sort(df["ventana_inicio"].unique())
    df["ventana"] = np.searchsorted(ventanas, df["ventana_inicio"].values)

    # Resultado ordenado: 0 visita, 1 empate, 2 local
    df["y"] = np.select(
        [df["goles_local"] > df["goles_visita"], df["goles_local"] == df["goles_visita"]], [2, 1], 0
    )

    # Equipos: un id por nombre (los nombres ya vienen homologados entre tablas)
    nombres = sorted(set(df["local"]) | set(df["visita"]))
    ids = {n: i for i, n in enumerate(nombres)}
    df["id_local"] = df["local"].map(ids)
    df["id_visita"] = df["visita"].map(ids)

    # Ascendido: equipo que no estuvo en la liga la temporada anterior
    presentes = (
        pd.concat([df[["liga", "temporada", "local"]].rename(columns={"local": "equipo"}),
                   df[["liga", "temporada", "visita"]].rename(columns={"visita": "equipo"})])
        .drop_duplicates()
    )
    previo = presentes.assign(temporada=presentes["temporada"] + 1, estuvo=True)
    presentes = presentes.merge(previo, on=["liga", "temporada", "equipo"], how="left")
    presentes["ascendido"] = presentes["estuvo"].isna() & (presentes["temporada"] > config.TEMP_INICIO)
    asc = presentes.set_index(["liga", "temporada", "equipo"])["ascendido"]
    df["ascendido_local"] = asc.reindex(list(zip(df["liga"], df["temporada"], df["local"]))).values
    df["ascendido_visita"] = asc.reindex(list(zip(df["liga"], df["temporada"], df["visita"]))).values
    return df


def tabla_equipos(df: pd.DataFrame) -> pd.DataFrame:
    largo = pd.concat([
        df[["id_local", "local", "liga", "temporada"]].set_axis(["equipo_id", "equipo", "liga", "temporada"], axis=1),
        df[["id_visita", "visita", "liga", "temporada"]].set_axis(["equipo_id", "equipo", "liga", "temporada"], axis=1),
    ])
    return (largo.groupby(["equipo_id", "equipo"])
            .agg(liga=("liga", "last"), primera_temporada=("temporada", "min"),
                 ultima_temporada=("temporada", "max"), temporadas=("temporada", "nunique"))
            .reset_index())


def validar(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve un informe de controles; lanza error si una llave se repite."""
    llave = ["liga", "temporada", "local", "visita"]
    duplicados = int(df.duplicated(llave).sum())
    if duplicados:
        raise ValueError(f"{duplicados} partidos repiten la llave (liga, temporada, local, visita)")
    conteo = df.groupby(["liga", "temporada"]).size().rename("partidos").reset_index()
    equipos = (pd.concat([df[["liga", "temporada", "local"]].rename(columns={"local": "e"}),
                          df[["liga", "temporada", "visita"]].rename(columns={"visita": "e"})])
               .groupby(["liga", "temporada"])["e"].nunique().rename("equipos").reset_index())
    inf = conteo.merge(equipos, on=["liga", "temporada"])
    inf["esperados"] = inf["equipos"] * (inf["equipos"] - 1)
    inf["completa"] = inf["partidos"] == inf["esperados"]
    inf["cuotas_faltantes"] = df.groupby(["liga", "temporada"])["b365_l"].apply(lambda s: s.isna().sum()).values
    inf["arco_faltante"] = df.groupby(["liga", "temporada"])["arco_local"].apply(lambda s: s.isna().sum()).values
    # Temporadas que faltan completas (por ejemplo, LaLiga 2006/07 no viene en la base)
    todas = pd.MultiIndex.from_product([sorted(df["liga"].unique()), range(df["temporada"].min(), df["temporada"].max() + 1)],
                                       names=["liga", "temporada"]).to_frame(index=False)
    inf = todas.merge(inf, on=["liga", "temporada"], how="left")
    inf["partidos"] = inf["partidos"].fillna(0).astype(int)
    inf["completa"] = inf["completa"].fillna(False).astype(bool)
    assert (df["goles_local"] >= 0).all() and (df["goles_visita"] >= 0).all()
    cuotas = df[["b365_l", "b365_e", "b365_v"]].dropna()
    assert (cuotas > 1).all().all(), "hay cuotas menores o iguales a 1"
    return inf


def manifiesto_crudo(ruta, url) -> dict:
    return {
        "archivo": str(ruta.name),
        "url": url,
        "sha256": sha256(ruta),
        "bytes": ruta.stat().st_size,
        "descargado": datetime.now().isoformat(timespec="seconds"),
    }


COLUMNAS_PARTIDO = [
    "partido_id", "liga", "temporada", "fecha", "hora", "ventana", "ventana_inicio",
    "local", "visita", "id_local", "id_visita", "ascendido_local", "ascendido_visita",
    "goles_local", "goles_visita", "resultado", "y", "goles_local_ht", "goles_visita_ht",
    "tiros_local", "tiros_visita", "arco_local", "arco_visita", "rojas_local", "rojas_visita", "fuente",
]
COLUMNAS_CUOTAS = ["partido_id", "b365_l", "b365_e", "b365_v", "max_l", "max_e", "max_v"]


def separar_tablas(df: pd.DataFrame, cierre: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tablas ``partidos`` y ``cuotas``; si hay CSV de football-data, une las cuotas de cierre."""
    partidos = df[COLUMNAS_PARTIDO].copy()
    cuotas = df[COLUMNAS_CUOTAS].copy()
    if cierre is not None:
        unidas = df[["partido_id", "liga", "fecha", "local", "visita"]].merge(
            cierre, on=["liga", "fecha", "local", "visita"], how="left")
        cuotas = cuotas.merge(unidas.drop(columns=["liga", "fecha", "local", "visita"]), on="partido_id", how="left")
    return partidos, cuotas
