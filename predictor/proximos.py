"""Próximos partidos (v1.4): la plataforma del apostador.

Para cada partido por jugar entrega las cuotas de Bet365, las probabilidades del mejor modelo (M1, el
elegido en la validación 2024/25), la apuesta candidata, un índice de riesgo de 1 a 10 y la
recomendación, con el monto sugerido.

Flujo de una actualización
1. **Resultados nuevos.** CSV de la temporada en curso de football-data.co.uk (la misma fuente de la
   base). Se agregan los partidos que la base no tiene; la llave es (liga, temporada, local, visita),
   que no se repite dentro de una temporada.
2. **Calendario.** ``fixtures.csv`` de football-data, con las cuotas del momento. Se quedan los partidos
   de las 5 ligas desde hoy que todavía no tienen resultado.
3. **Pronósticos sin reentrenar.** M1 (las 5 redes guardadas), M2 (los parámetros guardados) y M3 (el
   bosque de la configuración guardada, entrenado con 2016/17–2025/26) recorren toda la historia más
   los resultados nuevos. Todos los partidos por jugar forman una sola ventana final: cada pronóstico
   usa solo lo que se sabe hoy, igual que en el pipeline (notebooks 03 a 05).
4. **Mercado.** Probabilidades de Bet365 sin el margen de la casa (Shin).
5. **Decisión.** La apuesta candidata es el resultado con mayor ventaja de M1 (ventaja = p × cuota − 1).
   Se recomienda si la ventaja supera el umbral elegido en la validación (20%); el monto es un cuarto
   de Kelly con tope de 2% de la banca (notebook 06). Es la regla por partido de la v1.0: supone que
   el modelo distingue apuestas con valor. La regla validada (R1, v1.2) indica no apostar.
6. **Riesgo.** Probabilidad de perder la apuesta candidata en el escenario más pesimista entre M1, M2,
   M3 y el mercado (criterio maxmin de Gilboa y Schmeidler, 1989, para decidir con varios modelos
   plausibles): riesgo = ⌈10 · (1 − p_min)⌉, de 1 (menos de 10% de perderla) a 10 (más de 90%).

Sin conexión, ``simular`` arma el mismo flujo con la última ventana de la base como si fuera futura,
y sirve para comprobar que la plataforma reproduce los pronósticos del pipeline.
"""
from __future__ import annotations

import datetime as dt
import io
import json
import urllib.request
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config, db, decision, etl, mercado

URL_CALENDARIO = "https://www.football-data.co.uk/fixtures.csv"
RESULTADOS = ["Local", "Empate", "Visita"]
FRACCION_KELLY, TOPE_KELLY = 0.25, 0.02
FUENTES_RIESGO = {"M1_lstm": "M1 LSTM", "M2_poisson_dinamico": "M2 Poisson dinámico",
                  "M3_random_forest": "M3 Random Forest", "mercado": "Mercado"}
COLUMNAS_FD = {
    "FTHG": "goles_local", "FTAG": "goles_visita", "HTHG": "goles_local_ht", "HTAG": "goles_visita_ht",
    "HS": "tiros_local", "AS": "tiros_visita", "HST": "arco_local", "AST": "arco_visita",
    "HR": "rojas_local", "AR": "rojas_visita",
    "B365H": "b365_l", "B365D": "b365_e", "B365A": "b365_v", "MaxH": "max_l", "MaxD": "max_e", "MaxA": "max_v",
}


def url_temporada(liga: str, temporada: int) -> str:
    yy = f"{temporada % 100:02d}{(temporada + 1) % 100:02d}"
    return f"https://www.football-data.co.uk/mmz4281/{yy}/{liga}.csv"


# ------------------------------------------------------------------ lectura de football-data
def _bajar(url: str, segundos: int = 30) -> bytes:
    pedido = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (predictor-partidos)"})
    with urllib.request.urlopen(pedido, timeout=segundos) as r:
        return r.read()


def leer_csv(fuente) -> pd.DataFrame:
    """Lee un CSV de football-data desde bytes, una ruta o un archivo subido."""
    datos = fuente if isinstance(fuente, bytes) else (fuente.read() if hasattr(fuente, "read") else open(fuente, "rb").read())
    for codificacion in ("utf-8-sig", "latin-1"):
        try:
            d = pd.read_csv(io.BytesIO(datos), encoding=codificacion, on_bad_lines="skip")
            break
        except UnicodeDecodeError:
            continue
    d.columns = [str(c).replace("﻿", "").replace("ï»¿", "").strip() for c in d.columns]
    return d.dropna(how="all")


def _fechas(serie: pd.Series) -> pd.Series:
    s = serie.astype(str).str.strip()
    f = pd.to_datetime(s, format="%d/%m/%Y", errors="coerce")
    return f.fillna(pd.to_datetime(s, format="%d/%m/%y", errors="coerce"))


def _hora(serie) -> pd.Series:
    h = pd.Series(serie, dtype="object").fillna("").astype(str).str.strip()
    return h.where(h.str.len() != 5, h + ":00").replace("", None)


def normalizar(d: pd.DataFrame) -> pd.DataFrame:
    """Columnas de football-data -> columnas de la base, solo para las 5 ligas."""
    if "Div" not in d.columns or "HomeTeam" not in d.columns:
        raise ValueError("El archivo no tiene el formato de football-data.co.uk (faltan Div o HomeTeam).")
    d = d[d["Div"].isin(config.LIGAS)].reset_index(drop=True)
    out = pd.DataFrame({
        "liga": d["Div"].astype(str), "fecha": _fechas(d["Date"]),
        "hora": _hora(d["Time"]) if "Time" in d.columns else None,
        "local": d["HomeTeam"].astype(str).str.strip(), "visita": d["AwayTeam"].astype(str).str.strip(),
    })
    for origen, destino in COLUMNAS_FD.items():
        out[destino] = pd.to_numeric(d[origen], errors="coerce") if origen in d.columns else np.nan
    out = etl.homologar_nombres(out.dropna(subset=["fecha"]))
    out["temporada"] = out["fecha"].apply(etl.temporada)
    return out.reset_index(drop=True)


@dataclass
class Informe:
    """Qué se leyó, de dónde y qué no se pudo leer."""
    fuente: str = ""
    actualizado: str = ""
    resultados_nuevos: int = 0
    por_jugar: int = 0
    avisos: list = field(default_factory=list)

    def como_dict(self) -> dict:
        return dict(self.__dict__)


def descargar(temporada: int | None = None, segundos: int = 30) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Descarga los resultados de la temporada en curso (5 ligas) y el calendario con cuotas."""
    temporada = etl.temporada(pd.Timestamp.today().normalize()) if temporada is None else temporada
    avisos, partes = [], []
    for liga in config.LIGAS:
        try:
            partes.append(normalizar(leer_csv(_bajar(url_temporada(liga, temporada), segundos))))
        except Exception as e:  # noqa: BLE001 — se informa y se sigue con las demás ligas
            avisos.append(f"No se pudieron leer los resultados de {config.LIGAS[liga]}: {e}")
    resultados = pd.concat(partes, ignore_index=True) if partes else pd.DataFrame()
    try:
        calendario = normalizar(leer_csv(_bajar(URL_CALENDARIO, segundos)))
    except Exception as e:  # noqa: BLE001
        avisos.append(f"No se pudo leer el calendario: {e}")
        calendario = pd.DataFrame()
    return resultados, calendario, avisos


def separar_archivos(archivos: list) -> tuple[pd.DataFrame, pd.DataFrame]:
    """CSV subidos a mano: los que tienen goles son resultados; los que no, calendario."""
    res, cal = [], []
    for a in archivos:
        d = normalizar(leer_csv(a))
        jugados = d["goles_local"].notna() & d["goles_visita"].notna()
        res.append(d[jugados]); cal.append(d[~jugados])
    vacio = pd.DataFrame()
    return (pd.concat(res, ignore_index=True) if res else vacio, pd.concat(cal, ignore_index=True) if cal else vacio)


# ------------------------------------------------------------------ base extendida
def _llave(d: pd.DataFrame) -> pd.Series:
    return d["liga"].astype(str) + "|" + d["temporada"].astype(str) + "|" + d["local"] + "|" + d["visita"]


def extender(p: pd.DataFrame, cu: pd.DataFrame, resultados: pd.DataFrame, calendario: pd.DataFrame,
             hoy: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, list]:
    """Base + resultados nuevos + partidos por jugar (una sola ventana final).

    Devuelve (partidos, cuotas, ids por jugar, avisos). Los partidos por jugar quedan con goles vacíos.
    """
    avisos = []
    p = p.copy()
    cu = cu[cu["partido_id"].isin(p["partido_id"])]
    hechos = set(_llave(p))
    nuevos = resultados.copy() if len(resultados) else pd.DataFrame(columns=["liga", "temporada", "local", "visita"])
    if len(nuevos):
        nuevos = nuevos[nuevos["goles_local"].notna() & nuevos["goles_visita"].notna()]
        nuevos = nuevos[~_llave(nuevos).isin(hechos)].drop_duplicates(["liga", "temporada", "local", "visita"])
    hechos |= set(_llave(nuevos)) if len(nuevos) else set()
    por_jugar = calendario.copy() if len(calendario) else pd.DataFrame(columns=nuevos.columns)
    if len(por_jugar):
        por_jugar = por_jugar[(por_jugar["fecha"] >= hoy.normalize()) & ~_llave(por_jugar).isin(hechos)]
        por_jugar = por_jugar.drop_duplicates(["liga", "temporada", "local", "visita"])

    # equipos: el id de la base; un nombre desconocido recibe un id nuevo
    ids = dict(zip(p["local"], p["id_local"])) | dict(zip(p["visita"], p["id_visita"]))
    siguiente = int(max(ids.values())) + 1
    for nombre in sorted((set(nuevos.get("local", [])) | set(nuevos.get("visita", []))
                          | set(por_jugar.get("local", [])) | set(por_jugar.get("visita", []))) - set(ids)):
        ids[nombre] = siguiente
        siguiente += 1
        avisos.append(f"Equipo sin historial en la base: {nombre}. Parte como un ascendido.")

    # ascendido: el valor de la base para esa liga y temporada; si no está, si no jugó la anterior
    presentes = pd.concat([p[["liga", "temporada", "local", "ascendido_local"]].set_axis(["liga", "temporada", "equipo", "asc"], axis=1),
                           p[["liga", "temporada", "visita", "ascendido_visita"]].set_axis(["liga", "temporada", "equipo", "asc"], axis=1)])
    asc_base = presentes.drop_duplicates(["liga", "temporada", "equipo"]).set_index(["liga", "temporada", "equipo"])["asc"].to_dict()
    estuvo = set(zip(presentes["liga"], presentes["temporada"], presentes["equipo"]))

    def ascendido(liga, temporada, equipo):
        if (liga, temporada, equipo) in asc_base:
            return bool(asc_base[(liga, temporada, equipo)])
        return (liga, temporada - 1, equipo) not in estuvo

    # ventanas: las de la base se conservan; las nuevas siguen la misma regla (viernes o martes)
    mapa_ven = dict(zip(p["ventana_inicio"], p["ventana"]))
    if len(nuevos):
        nuevos = nuevos.assign(ventana_inicio=nuevos["fecha"].apply(etl.ventana_de_decision))
        for k, inicio in enumerate(sorted(set(nuevos["ventana_inicio"]) - set(mapa_ven))):
            mapa_ven[inicio] = int(p["ventana"].max()) + 1 + k
    ultima = max(mapa_ven.values())

    def filas(d: pd.DataFrame, futuro: bool, desde_id: int) -> pd.DataFrame:
        if not len(d):
            return pd.DataFrame(columns=p.columns)
        d = d.sort_values(["fecha", "liga", "local"]).reset_index(drop=True)
        out = pd.DataFrame({
            "partido_id": np.arange(desde_id, desde_id + len(d), dtype=np.int64),
            "liga": d["liga"], "temporada": d["temporada"].astype(np.int64), "fecha": d["fecha"], "hora": d["hora"],
            "ventana": (ultima + 1) if futuro else d["ventana_inicio"].map(mapa_ven).astype(np.int64),
            "ventana_inicio": hoy.normalize() if futuro else d["ventana_inicio"],
            "local": d["local"], "visita": d["visita"],
            "id_local": d["local"].map(ids).astype(np.int64), "id_visita": d["visita"].map(ids).astype(np.int64),
            "ascendido_local": [ascendido(l, t, e) for l, t, e in zip(d["liga"], d["temporada"], d["local"])],
            "ascendido_visita": [ascendido(l, t, e) for l, t, e in zip(d["liga"], d["temporada"], d["visita"])],
        })
        for c in ["goles_local", "goles_visita", "goles_local_ht", "goles_visita_ht", "tiros_local", "tiros_visita",
                  "arco_local", "arco_visita", "rojas_local", "rojas_visita"]:
            out[c] = np.nan if futuro else d[c].to_numpy(float)
        gl, gv = out["goles_local"], out["goles_visita"]
        out["resultado"] = None if futuro else np.select([gl > gv, gl == gv], ["H", "D"], "A")
        out["y"] = -1 if futuro else np.select([gl > gv, gl == gv], [2, 1], 0).astype(np.int64)
        out["fuente"] = "football-data.co.uk (calendario)" if futuro else "football-data.co.uk (actualización)"
        out["_b365"] = list(zip(d["b365_l"], d["b365_e"], d["b365_v"]))
        out["_max"] = list(zip(d["max_l"], d["max_e"], d["max_v"]))
        return out

    n0 = int(p["partido_id"].max()) + 1
    f_nuevos = filas(nuevos, False, n0)
    f_futuro = filas(por_jugar, True, n0 + len(f_nuevos))
    extra = pd.concat([f for f in (f_nuevos, f_futuro) if len(f)], ignore_index=True) if (len(f_nuevos) or len(f_futuro)) else None
    if extra is not None:
        cu_extra = pd.DataFrame({"partido_id": extra["partido_id"],
                                 **{c: [t[k] for t in extra["_b365"]] for k, c in enumerate(["b365_l", "b365_e", "b365_v"])},
                                 **{c: [t[k] for t in extra["_max"]] for k, c in enumerate(["max_l", "max_e", "max_v"])}})
        p = pd.concat([p, extra.drop(columns=["_b365", "_max"])[p.columns]], ignore_index=True)
        cu = pd.concat([cu, cu_extra[cu.columns.intersection(cu_extra.columns)]], ignore_index=True)
    p = p.astype({"partido_id": "int64", "ventana": "int64", "temporada": "int64", "id_local": "int64",
                  "id_visita": "int64", "y": "int64", "ascendido_local": bool, "ascendido_visita": bool})
    return p, cu, f_futuro["partido_id"].to_numpy(np.int64) if len(f_futuro) else np.array([], np.int64), avisos


# ------------------------------------------------------------------ pronósticos sin reentrenar
def _para_modelos(p: pd.DataFrame, futuros: np.ndarray) -> pd.DataFrame:
    """M1 y M2 necesitan goles numéricos: los partidos por jugar llevan 0 (no se usan; van al final)."""
    q = p.copy()
    f = q["partido_id"].isin(futuros)
    q.loc[f, ["goles_local", "goles_visita"]] = 0.0
    return q


def pronostico_m2(p: pd.DataFrame, futuros: np.ndarray) -> pd.DataFrame:
    from .poisson_dinamico import NOMBRES, PoissonDinamico
    par = json.loads((config.MODELOS / "poisson_dinamico.json").read_text())
    modelo = PoissonDinamico(_para_modelos(p, futuros))
    out, _ = modelo.pronosticar({k: float(par[k]) for k in NOMBRES})
    return out[out["partido_id"].isin(futuros)]


def pronostico_m1(p: pd.DataFrame, futuros: np.ndarray, dispositivo: str | None = None) -> pd.DataFrame:
    import torch

    from . import lstm_memoria as lm
    meta = json.loads((config.MODELOS / "lstm_memoria.json").read_text())
    campos = {k: meta[k] for k in lm.Configuracion.__dataclass_fields__ if k in meta and k != "semilla"}
    estados = torch.load(config.MODELOS / "lstm_memoria.pt", map_location="cpu")
    q = _para_modelos(p, futuros)
    dev = lm.elegir_dispositivo(dispositivo)
    datos = lm.Datos(q, dev)
    miembros, rhos = [], []
    for s, estado in zip(meta.get("semillas", [config.SEMILLA]), estados):
        ent = lm.Entrenador(q, lm.Configuracion(**campos, semilla=s), dispositivo=str(dev), datos=datos)
        ent.modelo.load_state_dict(estado)
        out, _ = ent.pronosticar(temp_hasta=int(q["temporada"].max()))
        miembros.append(out); rhos.append(ent.rho_)
    pron = lm.ensamblar(miembros, rhos)
    return pron[pron["partido_id"].isin(futuros)]


def _bosque(X: pd.DataFrame, objetivo: int):
    """Bosque de la configuración guardada para pronosticar ``objetivo`` (entrena hasta objetivo − 1).

    Se guarda en modelos/ con la versión de scikit-learn; si no sirve, se vuelve a entrenar (~1 minuto).
    """
    import joblib
    import sklearn

    from . import random_forest as rf
    meta = json.loads((config.MODELOS / "random_forest.json").read_text())
    mejor = {k: meta[k] for k in ("max_features", "min_samples_leaf", "n_corto")}
    n = int(meta.get("temporadas_entrena", 10))
    ruta = config.MODELOS / f"random_forest_{objetivo}.joblib"
    firma = {"objetivo": objetivo, "sklearn": sklearn.__version__, "mejor": mejor, "n": n}
    if ruta.exists():
        try:
            guardado = joblib.load(ruta)
            if guardado.get("firma") == firma:
                return guardado["modelo"], guardado["cols"]
        except Exception:  # noqa: BLE001 — archivo de otra versión: se reentrena
            pass
    modelo, cols, _ = rf.entrenar_final(X, mejor, objetivo, meta.get("calibracion", "ninguna"), n)
    try:
        joblib.dump({"firma": firma, "modelo": modelo, "cols": cols}, ruta, compress=3)
    except OSError:
        pass
    return modelo, cols


def pronostico_m3(p: pd.DataFrame, futuros: np.ndarray) -> pd.DataFrame:
    from . import elo, random_forest as rf, variables
    par = json.loads((config.MODELOS / "elo.json").read_text())
    e = elo.elo_historico(p, par["k"], par["ventaja"])
    X = variables.construir(p, e)
    objetivo = int(p.loc[p["partido_id"].isin(futuros), "temporada"].max())
    modelo, cols = _bosque(X, objetivo)
    q = X[X["partido_id"].isin(futuros)]
    pr = rf.proba_lev(modelo, q[cols])
    return pd.DataFrame({"partido_id": q["partido_id"].to_numpy(), "p_l": pr[:, 0], "p_e": pr[:, 1], "p_v": pr[:, 2]})


def pronosticar(p: pd.DataFrame, futuros: np.ndarray, avance=None) -> dict[str, pd.DataFrame]:
    """Pronósticos de M1, M2 y M3 para los partidos por jugar. ``avance(texto)`` informa el paso."""
    salida = {}
    for clave, texto, fn in [("M2_poisson_dinamico", "M2 Poisson dinámico", pronostico_m2),
                             ("M1_lstm", "M1 LSTM (5 redes)", pronostico_m1),
                             ("M3_random_forest", "M3 Random Forest", pronostico_m3)]:
        if avance:
            avance(f"Pronosticando con {texto}…")
        salida[clave] = fn(p, futuros).set_index("partido_id")[["p_l", "p_e", "p_v"]]
    return salida


# ------------------------------------------------------------------ decisión y riesgo
def riesgo(p_min: np.ndarray) -> np.ndarray:
    """Índice de 1 a 10: ⌈10 · probabilidad de perder⌉ con la probabilidad pesimista de ganar."""
    perder = 1 - np.asarray(p_min, float)
    return np.clip(np.ceil(10 * perder - 1e-9), 1, 10).astype(int)


def evaluar(probs: dict[str, np.ndarray], cuotas: np.ndarray, umbral: float) -> pd.DataFrame:
    """Apuesta candidata (mayor ventaja de M1), riesgo, recomendación y fracción de Kelly.

    ``probs``: matrices (n, 3) L–E–V de M1_lstm, M2_poisson_dinamico, M3_random_forest y mercado.
    """
    ap = decision.elegir_apuestas(probs["M1_lstm"], cuotas, umbral)
    k = ap["resultado_apostado"].to_numpy()
    filas = np.arange(len(k))
    fuentes = list(FUENTES_RIESGO)
    p_cand = np.column_stack([np.asarray(probs[f], float)[filas, k] for f in fuentes])
    p_cand_ok = np.where(np.isnan(p_cand), np.inf, p_cand)
    j = p_cand_ok.argmin(axis=1)
    p_min = p_cand_ok[filas, j]
    p_min = np.where(np.isinf(p_min), np.nan, p_min)
    kelly = (FRACCION_KELLY * (ap["p"] * ap["cuota"] - 1) / (ap["cuota"] - 1)).clip(0, TOPE_KELLY)
    return pd.DataFrame({
        "candidata": np.array(RESULTADOS)[k], "candidata_idx": k, "cuota_candidata": ap["cuota"].to_numpy(),
        "p_candidata": ap["p"].to_numpy(), "ventaja": ap["ventaja"].to_numpy(),
        "p_pesimista": p_min, "fuente_pesimista": np.array([FUENTES_RIESGO[f] for f in fuentes])[j],
        "riesgo": riesgo(np.nan_to_num(p_min, nan=0.0)), "recomienda": ap["apuesta"].to_numpy(),
        "fraccion_banca": np.where(ap["apuesta"], kelly, 0.0),
    })


def tabla(p: pd.DataFrame, cu: pd.DataFrame, futuros: np.ndarray, pron: dict[str, pd.DataFrame],
          umbral: float) -> pd.DataFrame:
    """Una fila por partido por jugar, con todo lo que muestra la plataforma."""
    q = p[p["partido_id"].isin(futuros)].merge(cu, on="partido_id", how="left").sort_values(["fecha", "hora", "liga", "local"])
    ids = q["partido_id"].to_numpy()
    cuotas = q[["b365_l", "b365_e", "b365_v"]].to_numpy(float)
    probs = {m: pron[m].reindex(ids).to_numpy(float) for m in ("M1_lstm", "M2_poisson_dinamico", "M3_random_forest")}
    probs["mercado"] = mercado.shin(cuotas)
    ev = evaluar(probs, cuotas, umbral)
    out = pd.DataFrame({
        "partido_id": ids, "fecha": q["fecha"].to_numpy(), "hora": q["hora"].to_numpy(), "liga": q["liga"].to_numpy(),
        "liga_nombre": q["liga"].map(config.LIGAS).to_numpy(), "temporada": q["temporada"].to_numpy(),
        "local": q["local"].to_numpy(), "visita": q["visita"].to_numpy(),
        "b365_l": cuotas[:, 0], "b365_e": cuotas[:, 1], "b365_v": cuotas[:, 2],
    })
    for m, pref in (("M1_lstm", ""), ("M2_poisson_dinamico", "m2_"), ("M3_random_forest", "m3_"), ("mercado", "mercado_")):
        for j, s in enumerate("lev"):
            out[f"{pref}p_{s}"] = probs[m][:, j]
    out = pd.concat([out, ev], axis=1)
    out["con_cuotas"] = ~np.isnan(cuotas).any(axis=1)
    out.loc[~out["con_cuotas"], ["recomienda"]] = False
    out.loc[~out["con_cuotas"], ["fraccion_banca"]] = 0.0
    return out.reset_index(drop=True)


def _umbral() -> float:
    try:
        return float(db.leer("select umbral from configuracion_decision")["umbral"].iloc[0])
    except Exception:  # noqa: BLE001
        return 0.20


# ------------------------------------------------------------------ orquestación
def actualizar(archivos: list | None = None, hoy: pd.Timestamp | None = None, guardar: bool = True,
               avance=None) -> tuple[pd.DataFrame, Informe]:
    """Descarga (o lee ``archivos``), extiende la base, pronostica y guarda la tabla ``proximos``."""
    hoy = pd.Timestamp.today().normalize() if hoy is None else pd.Timestamp(hoy).normalize()
    informe = Informe(actualizado=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))
    if avance:
        avance("Leyendo resultados y calendario…")
    if archivos:
        resultados, calendario = separar_archivos(archivos)
        informe.fuente = "archivos subidos (" + ", ".join(getattr(a, "name", str(a)) for a in archivos) + ")"
    else:
        resultados, calendario, avisos = descargar()
        informe.avisos += avisos
        informe.fuente = "football-data.co.uk (resultados de la temporada y fixtures.csv)"
    p, cu = db.partidos(), db.leer("select * from cuotas")
    p, cu, futuros, avisos = extender(p, cu, resultados, calendario, hoy)
    informe.avisos += avisos
    informe.resultados_nuevos = int((p["fuente"] == "football-data.co.uk (actualización)").sum())
    informe.por_jugar = len(futuros)
    if not len(futuros):
        informe.avisos.append("No hay partidos por jugar en el calendario leído (desde hoy, 5 ligas). football-data "
                              "publica las cuotas del fin de semana los viernes en la tarde y las de mitad de semana "
                              "los martes en la tarde (hora del Reino Unido): conviene actualizar después.")
        return pd.DataFrame(), informe
    pron = pronosticar(p, futuros, avance)
    out = tabla(p, cu, futuros, pron, _umbral()).assign(modo="en vivo")
    if guardar:
        _guardar(out, informe)
    return out, informe


def _guardar(out: pd.DataFrame, informe: Informe):
    """Guarda la tabla en la base para la próxima vez que se abra la app; si la base está ocupada, avisa."""
    try:
        db.escribir("proximos", out.assign(actualizado=informe.actualizado))
        db.escribir("proximos_informe", pd.DataFrame([{**informe.como_dict(),
                                                         "avisos": json.dumps(informe.avisos, ensure_ascii=False)}]))
    except Exception as e:  # noqa: BLE001 — p. ej., la base abierta en otro programa
        informe.avisos.append(f"No se pudo guardar en la base ({e}); la tabla se ve solo en esta sesión.")


def cargar_guardado() -> tuple[pd.DataFrame | None, dict | None]:
    """Última tabla guardada por ``actualizar`` o ``simular`` (None si no hay)."""
    try:
        t = db.leer("select * from proximos")
        inf = db.leer("select * from proximos_informe").iloc[0].to_dict()
        inf["avisos"] = json.loads(inf.get("avisos") or "[]")
        return t, inf
    except Exception:  # noqa: BLE001 — todavía no se ha actualizado
        return None, None


def ventana_demo(p: pd.DataFrame, minimo: int = 10) -> int:
    """La ventana más reciente de la base con al menos ``minimo`` partidos (una fecha completa)."""
    n = p.groupby("ventana").size()
    return int(n[n >= minimo].index.max())


def simular(ventana: int | None = None, guardar: bool = False, avance=None) -> tuple[pd.DataFrame, Informe]:
    """Demostración sin conexión: una ventana de la base (la última fecha completa por defecto) hace de fecha futura.

    Usa solo la historia anterior a esa ventana, así que sus pronósticos deben coincidir con los que
    guardó el pipeline. La tabla trae además el resultado real, para comparar.
    """
    p, cu = db.partidos(), db.leer("select * from cuotas")
    ventana = ventana_demo(p) if ventana is None else int(ventana)
    real = p[p["ventana"] == ventana].copy()
    historia = p[p["ventana"] < ventana]
    hoy = real["fecha"].min()
    futuros = real["partido_id"].to_numpy(np.int64)
    q = pd.concat([historia, real.assign(**{c: np.nan for c in ["goles_local", "goles_visita", "goles_local_ht",
                                                               "goles_visita_ht", "tiros_local", "tiros_visita",
                                                               "arco_local", "arco_visita", "rojas_local", "rojas_visita"]},
                                         resultado=None, y=-1)], ignore_index=True)
    informe = Informe(fuente=f"demostración: fecha del {hoy:%d/%m/%Y} de la base, como si fuera futura",
                      actualizado=dt.datetime.now().strftime("%Y-%m-%d %H:%M"), por_jugar=len(futuros))
    pron = pronosticar(q, futuros, avance)
    out = tabla(q, cu, futuros, pron, _umbral()).assign(modo="demostración")
    reales = real.set_index("partido_id")
    out["marcador"] = [f"{int(reales.loc[i, 'goles_local'])}–{int(reales.loc[i, 'goles_visita'])}" for i in out["partido_id"]]
    out["resultado_real"] = [RESULTADOS[2 - int(reales.loc[i, "y"])] for i in out["partido_id"]]
    if guardar:
        _guardar(out, informe)
    return out, informe


# ------------------------------------------------------------------ validación del índice de riesgo
def validar_riesgo(oos: pd.DataFrame, base: pd.DataFrame, cu: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tasa real de pérdida de la apuesta candidata por nivel de riesgo, con pronósticos fuera de muestra.

    ``oos``: pronósticos (temporada, partido_id, modelo, p_l, p_e, p_v) de M1, M2 y M3. Devuelve la tabla
    por partido y el resumen por nivel. Si el índice ordena bien el riesgo, la pérdida real sube con él.
    """
    anchas = {m: oos[oos["modelo"] == m].set_index("partido_id")[["p_l", "p_e", "p_v"]]
              for m in ("M1_lstm", "M2_poisson_dinamico", "M3_random_forest")}
    ids = anchas["M1_lstm"].index
    for m in anchas:
        ids = ids.intersection(anchas[m].index)
    q = base[base["partido_id"].isin(ids)].merge(cu, on="partido_id").dropna(subset=["b365_l", "b365_e", "b365_v"])
    ids = q["partido_id"].to_numpy()
    cuotas = q[["b365_l", "b365_e", "b365_v"]].to_numpy(float)
    probs = {m: anchas[m].reindex(ids).to_numpy(float) for m in anchas}
    probs["mercado"] = mercado.shin(cuotas)
    ev = evaluar(probs, cuotas, 0.20)
    real = np.where(q["y"].to_numpy() == 2, 0, np.where(q["y"].to_numpy() == 1, 1, 2))
    ev = ev.assign(partido_id=ids, temporada=q["temporada"].to_numpy(),
                   pierde=(ev["candidata_idx"].to_numpy() != real))
    ev["ganancia"] = np.where(ev["pierde"], -1.0, ev["cuota_candidata"] - 1)
    resumen = (ev.groupby("riesgo")
               .agg(apuestas=("pierde", "size"), perdida_real=("pierde", "mean"),
                    perdida_pesimista=("p_pesimista", lambda s: float((1 - s).mean())),
                    perdida_m1=("p_candidata", lambda s: float((1 - s).mean())),
                    cuota_media=("cuota_candidata", "mean"), roi_real=("ganancia", "mean"))
               .reset_index())
    resumen["rango_teorico"] = [f"{10 * (r - 1)}% a {10 * r}%" for r in resumen["riesgo"]]
    return ev, resumen
