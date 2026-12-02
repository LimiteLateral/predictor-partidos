"""Extracción de características para el Random Forest (M3).

Cada partido es una fila con variables del local y de la visita, calculadas solo
con partidos de ventanas de decisión anteriores (nada del mismo fin de semana).

Grupos (ver el planteamiento, sección M3):
- Último partido: puntos (0, 1 o 3) y diferencia de goles.
- Forma corta: puntos por partido, goles y tiros al arco a favor y en contra en
  los últimos N partidos (N = 5; en validación se prueba N = 9).
- Rivales recientes: Elo medio de los últimos N rivales.
- Forma larga: porcentaje de victorias y de empates en los últimos 182 días.
- Tabla: posición / número de equipos y jornada.
- Fuerza acumulada: Elo antes del partido.
- Descanso: días desde el último partido de liga.
- Diferencias local − visita, liga (una columna por liga) y marca de ascendido.
- Pi-ratings (Constantinou y Fenton, 2013), opcionales: rating de local del local,
  rating de visita de la visita y diferencia de goles esperada. Se prueban en el
  estudio del notebook 05 y entran solo si la regla de decisión las acepta.

Si el último partido del equipo es de hace más de 300 días (un ascendido que
vuelve), la forma corta y el último partido quedan vacíos y se imputan.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, pi_ratings

DIAS_FORMA_LARGA = 182
DIAS_MAX_FORMA = 300
GRUPOS_BASE = {
    "ultimo_partido": ["ult_pts", "ult_dg"],
    "forma_corta": ["ppg{n}", "gf{n}", "gc{n}"],
    "tiros_al_arco": ["arco_f{n}", "arco_c{n}"],
    "rivales_recientes": ["elo_rivales{n}"],
    "forma_larga": ["pct_victorias_6m", "pct_empates_6m"],
    "tabla": ["posicion", "jornada"],
    "elo": ["elo"],
    "descanso": ["descanso"],
    "ascendido": ["ascendido"],
}


def _largo(p: pd.DataFrame, elo: pd.DataFrame) -> pd.DataFrame:
    base = p.join(elo)
    loc = pd.DataFrame({
        "partido_id": base["partido_id"], "ventana": base["ventana"], "fecha": base["fecha"],
        "temporada": base["temporada"], "liga": base["liga"], "equipo": base["id_local"], "lado": "l",
        "gf": base["goles_local"], "gc": base["goles_visita"], "arco_f": base["arco_local"], "arco_c": base["arco_visita"],
        "elo": base["elo_local"], "elo_rival": base["elo_visita"], "ascendido": base["ascendido_local"].astype(float),
    })
    vis = pd.DataFrame({
        "partido_id": base["partido_id"], "ventana": base["ventana"], "fecha": base["fecha"],
        "temporada": base["temporada"], "liga": base["liga"], "equipo": base["id_visita"], "lado": "v",
        "gf": base["goles_visita"], "gc": base["goles_local"], "arco_f": base["arco_visita"], "arco_c": base["arco_local"],
        "elo": base["elo_visita"], "elo_rival": base["elo_local"], "ascendido": base["ascendido_visita"].astype(float),
    })
    largo = pd.concat([loc, vis], ignore_index=True).sort_values(["equipo", "fecha", "partido_id"]).reset_index(drop=True)
    largo["pts"] = np.select([largo["gf"] > largo["gc"], largo["gf"] == largo["gc"]], [3, 1], 0).astype(float)
    largo["victoria"] = (largo["gf"] > largo["gc"]).astype(float)
    largo["empate"] = (largo["gf"] == largo["gc"]).astype(float)
    return largo


def _historial(largo: pd.DataFrame, ns=(5, 9)) -> pd.DataFrame:
    """Variables de historial por equipo con sumas acumuladas (solo ventanas anteriores)."""
    salida = []
    for _, g in largo.groupby("equipo", sort=False):
        ven = g["ventana"].to_numpy()
        fechas = g["fecha"].to_numpy()
        hi = np.searchsorted(ven, ven, side="left")  # n.º de partidos en ventanas anteriores
        res = pd.DataFrame(index=g.index)
        tiene = hi > 0
        ult = np.where(tiene, hi - 1, 0)
        dias_ult = (fechas - fechas[ult]).astype("timedelta64[D]").astype(float)
        vigente = tiene & (dias_ult <= DIAS_MAX_FORMA)
        res["ult_pts"] = np.where(vigente, g["pts"].to_numpy()[ult], np.nan)
        res["ult_dg"] = np.where(vigente, (g["gf"] - g["gc"]).to_numpy()[ult], np.nan)
        res["descanso"] = np.where(tiene, np.minimum(dias_ult, 60), np.nan)
        for n in ns:
            lo = np.maximum(hi - n, 0)
            cnt = (hi - lo).astype(float)
            for col, nombre in [("pts", f"ppg{n}"), ("gf", f"gf{n}"), ("gc", f"gc{n}"), ("elo_rival", f"elo_rivales{n}")]:
                cs = np.r_[0.0, np.cumsum(g[col].to_numpy(float))]
                res[nombre] = np.where(vigente, (cs[hi] - cs[lo]) / np.maximum(cnt, 1), np.nan)
            for col, nombre in [("arco_f", f"arco_f{n}"), ("arco_c", f"arco_c{n}")]:
                v = g[col].to_numpy(float)
                ok = ~np.isnan(v)
                cs = np.r_[0.0, np.cumsum(np.nan_to_num(v))]
                cc = np.r_[0.0, np.cumsum(ok.astype(float))]
                k = cc[hi] - cc[lo]
                res[nombre] = np.where(vigente & (k > 0), (cs[hi] - cs[lo]) / np.maximum(k, 1), np.nan)
        # forma larga: partidos en [inicio de ventana − 182 días, inicio de ventana)
        lo6 = np.searchsorted(fechas, fechas - np.timedelta64(DIAS_FORMA_LARGA, "D"), side="left")
        lo6 = np.minimum(lo6, hi)
        n6 = (hi - lo6).astype(float)
        cw = np.r_[0.0, np.cumsum(g["victoria"].to_numpy())]
        cd = np.r_[0.0, np.cumsum(g["empate"].to_numpy())]
        res["pct_victorias_6m"] = np.where(n6 > 0, (cw[hi] - cw[lo6]) / np.maximum(n6, 1), np.nan)
        res["pct_empates_6m"] = np.where(n6 > 0, (cd[hi] - cd[lo6]) / np.maximum(n6, 1), np.nan)
        salida.append(res)
    return pd.concat(salida).reindex(largo.index)


def _tabla(p: pd.DataFrame) -> pd.DataFrame:
    """Posición relativa y jornada de cada equipo antes de cada ventana, dentro de su liga y temporada."""
    filas = []
    for (liga, temp), g in p.sort_values(["ventana", "partido_id"]).groupby(["liga", "temporada"], sort=False):
        equipos = sorted(set(g["id_local"]) | set(g["id_visita"]))
        n_eq = len(equipos)
        pts = dict.fromkeys(equipos, 0); dg = dict.fromkeys(equipos, 0); gf = dict.fromkeys(equipos, 0)
        jug = dict.fromkeys(equipos, 0)
        for _, w in g.groupby("ventana", sort=True):
            orden = sorted(equipos, key=lambda e: (-pts[e], -dg[e], -gf[e]))
            pos = {e: k + 1 for k, e in enumerate(orden)}
            for r in w.itertuples(index=False):
                for e, lado in ((r.id_local, "l"), (r.id_visita, "v")):
                    filas.append((r.partido_id, lado, pos[e] / n_eq if jug[e] > 0 else np.nan, jug[e]))
            for r in w.itertuples(index=False):
                gl, gv = r.goles_local, r.goles_visita
                for e, a, b in ((r.id_local, gl, gv), (r.id_visita, gv, gl)):
                    pts[e] += 3 if a > b else (1 if a == b else 0)
                    dg[e] += a - b; gf[e] += a; jug[e] += 1
    return pd.DataFrame(filas, columns=["partido_id", "lado", "posicion", "jornada"])


COLUMNAS_PI = ["pi_casa_l", "pi_fuera_v", "pi_dif"]


def construir(p: pd.DataFrame, elo: pd.DataFrame, ns=(5, 9)) -> pd.DataFrame:
    """Tabla ancha: una fila por partido con variables de local (_l), visita (_v) y diferencias."""
    pi = pi_ratings.pi_historico(p)
    largo = _largo(p, elo)
    hist = _historial(largo, ns)
    largo = pd.concat([largo, hist], axis=1)
    tabla = _tabla(p)
    largo = largo.merge(tabla, on=["partido_id", "lado"], how="left")
    cols = ["ult_pts", "ult_dg", "descanso", "pct_victorias_6m", "pct_empates_6m", "posicion", "jornada", "elo",
            "ascendido"] + [f"{c}{n}" for n in ns for c in ("ppg", "gf", "gc", "elo_rivales", "arco_f", "arco_c")]
    l = largo[largo["lado"] == "l"].set_index("partido_id")[cols].add_suffix("_l")
    v = largo[largo["lado"] == "v"].set_index("partido_id")[cols].add_suffix("_v")
    X = p.set_index("partido_id")[["liga", "temporada", "ventana", "y"]].join(l).join(v)
    for n in ns:
        X[f"dif_ppg{n}"] = X[f"ppg{n}_l"] - X[f"ppg{n}_v"]
    X["dif_victorias_6m"] = X["pct_victorias_6m_l"] - X["pct_victorias_6m_v"]
    X["dif_posicion"] = X["posicion_l"] - X["posicion_v"]
    X["dif_elo"] = X["elo_l"] - X["elo_v"]
    for liga in config.LIGAS:
        X[f"liga_{liga}"] = (X["liga"] == liga).astype(float)
    X = X.join(pi.set_index(p.loc[pi.index, "partido_id"].to_numpy()))
    return X.reset_index()


def columnas(n: int, pi: bool = False) -> list[str]:
    """Variables del modelo con forma corta de n partidos (y pi-ratings si ``pi``)."""
    base = []
    for g, cols in GRUPOS_BASE.items():
        for c in cols:
            nombre = c.format(n=n)
            base += [f"{nombre}_l", f"{nombre}_v"]
    base = list(dict.fromkeys(base))
    extra = COLUMNAS_PI if pi else []
    return base + [f"dif_ppg{n}", "dif_victorias_6m", "dif_posicion", "dif_elo"] + [f"liga_{l}" for l in config.LIGAS] + extra


def grupos(n: int, pi: bool = False) -> dict[str, list[str]]:
    """Grupos para la importancia por permutación agrupada."""
    out = {}
    for g, cols in GRUPOS_BASE.items():
        out[g] = [f"{c.format(n=n)}_{lado}" for c in cols for lado in ("l", "v")]
    out["forma_corta"] += [f"dif_ppg{n}"]
    out["forma_larga"] += ["dif_victorias_6m"]
    out["tabla"] += ["dif_posicion"]
    out["elo"] += ["dif_elo"]
    out["liga"] = [f"liga_{l}" for l in config.LIGAS]
    if pi:
        out["pi_ratings"] = list(COLUMNAS_PI)
    return out
