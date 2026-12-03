"""Datos del tablero de BI (v1.3).

Cada función arma una tabla a partir de la base del proyecto (data/predictor.duckdb) y de los
resultados guardados por los notebooks 01 a 07. ``exportar()`` escribe cada tabla como JSON
``{rows, meta}`` en reportes/tablero/; ``meta`` lleva el código de la función que la generó y la
tabla de entrada, para que el tablero muestre de dónde sale cada número. ``leer()`` carga un archivo
exportado como DataFrame; la página *Tablero de BI* de la app (app/tablero_bi.py) usa solo esos archivos.
"""
from __future__ import annotations

import datetime as dt
import inspect
import json
import math

import numpy as np
import pandas as pd

from . import amplitud, config, db, metricas, regla_apuesta

NOMBRES = {"M1_lstm": "M1 LSTM", "M2_poisson_dinamico": "M2 Poisson dinámico", "M3_random_forest": "M3 Random Forest",
           "fusion_tardia": "Fusión M1+M2+M3", "dc_pesos": "Dixon–Coles con pesos", "dc_estatico": "Dixon–Coles estático",
           "elo": "Elo", "mercado_b365_shin": "Mercado (Bet365)"}
ROL = {"M1_lstm": "Propuesto", "M2_poisson_dinamico": "Propuesto", "M3_random_forest": "Propuesto",
       "fusion_tardia": "Propuesto", "dc_pesos": "Control", "dc_estatico": "Control", "elo": "Control",
       "mercado_b365_shin": "Referencia"}
LIGAS = {"E0": "Premier League", "SP1": "LaLiga", "I1": "Serie A", "D1": "Bundesliga", "F1": "Ligue 1"}
SALIDA = config.RAIZ / "reportes" / "tablero"


def _temp(t: int) -> str:
    return f"{t}/{str(t + 1)[2:]}"


def _rps(q: pd.DataFrame, cols=("p_l", "p_e", "p_v")) -> np.ndarray:
    return metricas.rps(q[list(cols)].to_numpy(), q["y"].to_numpy())


def resumen_datos() -> pd.DataFrame:
    """Tamaño de la base: partidos, temporadas, ligas y equipos."""
    p = db.partidos()
    return pd.DataFrame([{"partidos": len(p), "temporadas": p["temporada"].nunique(), "ligas": p["liga"].nunique(),
                          "equipos": int(pd.concat([p["local"], p["visita"]]).nunique()),
                          "desde": _temp(int(p["temporada"].min())), "hasta": _temp(int(p["temporada"].max())),
                          "ultimo_partido": p["fecha"].max().strftime("%Y-%m-%d")}])


def metricas_modelos() -> pd.DataFrame:
    """RPS y log-loss por modelo en la validación (2024/25) y la prueba (2025/26), con la brecha frente al mercado."""
    m = db.leer("select * from metricas")
    inv = {v: k for k, v in {**NOMBRES, "mercado_b365_shin": "Mercado (Bet365 Shin)"}.items()}
    m["clave"] = m["modelo"].map(inv)
    mer = m[m.clave == "mercado_b365_shin"].set_index("temporada")["rps"]
    m["brecha_mercado"] = m["rps"] - m["temporada"].map(mer)
    m["modelo"] = m["clave"].map(NOMBRES)
    m["rol"] = m["clave"].map(ROL)
    m["etapa"] = np.where(m["temporada"] == config.TEMP_PRUEBA, "Prueba", "Validación")
    m["temporada"] = m["temporada"].map(_temp)
    return m[["modelo", "rol", "temporada", "etapa", "partidos", "rps", "log_loss", "brecha_mercado"]].sort_values(
        ["etapa", "rps"])


def brecha_temporada() -> pd.DataFrame:
    """RPS fuera de muestra por temporada (2015/16–2024/25) de cada modelo y del mercado, en los mismos partidos."""
    mejor = json.loads((config.MODELOS / "random_forest.json").read_text())
    oos = regla_apuesta.pronosticos_oos(db.partidos(), None, mejor)
    base = regla_apuesta.base_partidos()
    filas = []
    for (m, t), g in oos.groupby(["modelo", "temporada"]):
        q = g.merge(base, on="partido_id")
        r_mod, r_mer = _rps(q).mean(), _rps(q, ("m_l", "m_e", "m_v")).mean()
        filas.append({"temporada": _temp(int(t)), "modelo": NOMBRES[m], "partidos": len(q),
                      "rps": r_mod, "rps_mercado": r_mer, "brecha": r_mod - r_mer})
    return pd.DataFrame(filas).sort_values(["modelo", "temporada"])


def por_liga() -> pd.DataFrame:
    """RPS de cada modelo y del mercado por liga en la prueba 2025/26."""
    p = db.partidos()
    p = p[p.temporada == config.TEMP_PRUEBA]
    pron = db.pronosticos(list(NOMBRES))
    filas = []
    for m in NOMBRES:
        q = pron[pron.modelo == m].merge(p[["partido_id", "liga", "y"]], on="partido_id")
        q["rps"] = _rps(q)
        for liga, g in q.groupby("liga"):
            filas.append({"liga": LIGAS[liga], "modelo": NOMBRES[m], "rol": ROL[m], "partidos": len(g), "rps": g["rps"].mean()})
    t = pd.DataFrame(filas)
    mer = t[t.modelo == NOMBRES["mercado_b365_shin"]].set_index("liga")["rps"]
    t["brecha"] = t["rps"] - t["liga"].map(mer)
    return t


def hipotesis() -> pd.DataFrame:
    """Pruebas H1–H3 (Diebold–Mariano unilateral con Holm, prueba 2025/26) y H4 (inclusión frente al mercado)."""
    h = db.leer("select * from pruebas_hipotesis")
    h = h[h.temporada == config.TEMP_PRUEBA]
    texto = {"H1": "Los modelos propuestos superan a los controles", "H2": "El tiempo dentro del modelo aporta",
             "H3": "La red aporta frente al Poisson dinámico"}
    filas = [{"hipotesis": r.hipotesis, "pregunta": texto[r.hipotesis], "comparacion": f"{r.modelo_a} frente a {r.modelo_b}",
              "temporada": _temp(int(r.temporada)), "efecto": r.dif_media, "p": r.p_unilateral, "p_holm": r.p_holm,
              "se_cumple": "Sí" if r.p_holm < 0.05 else "No"} for r in h.itertuples()]
    inc = db.leer("select * from prueba_inclusion")
    filas += [{"hipotesis": "H4", "pregunta": "El modelo tiene información que el precio no tiene",
               "comparacion": f"{r.modelo} junto al mercado", "temporada": _temp(int(r.temporada)),
               "efecto": r.coef_modelo, "p": r.p_unilateral, "p_holm": None,
               "se_cumple": "Sí" if r.p_unilateral < 0.05 else "No"} for r in inc.itertuples()]
    t = pd.DataFrame(filas)
    t.insert(0, "id", [f"{h}-{i + 1}" for i, h in enumerate(t["hipotesis"])])
    return t


def decision() -> pd.DataFrame:
    """Recomendación vigente: modelo de decisión, umbral y condiciones de la regla en 2024/25."""
    d = db.leer("select * from decision_validacion")
    d["modelo"] = d["modelo"].map(NOMBRES)
    d["recomendacion"] = np.where(d["apostar"], "Apostar", "No apostar")
    return d[["modelo", "regla", "umbral", "apostar_r0", "crecimiento_teorico", "p_superioridad", "cond_a",
              "p_reality_check", "cond_b", "apostar", "recomendacion"]]


def regla_backtest() -> pd.DataFrame:
    """Backtest de las reglas de apuesta 2016/17–2024/25, procedimiento de producción."""
    bt = db.leer("select * from backtest_regla")
    bt = bt[bt.procedimiento == "producción"].copy()
    bt["modelo"] = bt["modelo"].map(NOMBRES)
    bt["banca_r0"] = np.where(bt["apostar_r0"], bt["banca_si_apuesta"], 100.0)
    bt["banca_r1"] = np.where(bt["apostar_r1"], bt["banca_si_apuesta"], 100.0)
    bt["temporada"] = bt["temporada"].map(lambda t: _temp(int(t)))
    return bt[["temporada", "modelo", "umbral", "apostar_r0", "apostar_r1", "crecimiento_teorico", "p_superioridad",
               "p_reality_check", "apuestas_si_apuesta", "roi_si_apuesta", "ganancia_si_apuesta", "banca_si_apuesta",
               "ganancia_r0", "ganancia_r1", "banca_r0", "banca_r1"]]


def regla_resumen() -> pd.DataFrame:
    """Totales del backtest por procedimiento: temporadas en que apuesta, apuestas, ganancia y crecimiento de la banca."""
    t = regla_apuesta.resumen_backtest(db.leer("select * from backtest_regla")).reset_index()
    t["procedimiento"] = t["procedimiento"].map(lambda x: NOMBRES.get(x, "Producción (modelo elegido cada año)"))
    return t


def ventaja_realizada() -> pd.DataFrame:
    """Ventaja estimada frente a ganancia realizada por tramo, todas las temporadas fuera de muestra."""
    mejor = json.loads((config.MODELOS / "random_forest.json").read_text())
    oos = regla_apuesta.pronosticos_oos(db.partidos(), None, mejor)
    c = regla_apuesta.curva_ventaja(oos)
    c["tramo"] = c["tramo"].map(lambda iv: f"{iv.left:.0%} a {iv.right:.0%}" if np.isfinite(iv.right) else f"{iv.left:.0%} o más")
    c["modelo"] = c["modelo"].map(NOMBRES)
    return c


def banca_prueba() -> pd.DataFrame:
    """Banca con un cuarto de Kelly en 2025/26 si se hubiera seguido la regla anterior (umbral 20%, M1)."""
    c = db.leer("select * from curva_banca")
    c["modelo"] = c["modelo"].map(NOMBRES)
    c["fecha"] = pd.to_datetime(c["fecha"]).dt.strftime("%Y-%m-%d")
    return c[["fecha", "modelo", "apuestas", "banca"]]


def monitoreo() -> pd.DataFrame:
    """RPS móvil de 300 partidos del modelo de decisión y del mercado en 2025/26, un punto por día."""
    m = db.leer("select * from monitoreo").dropna(subset=["brecha"])
    m["fecha"] = pd.to_datetime(m["fecha"]).dt.strftime("%Y-%m-%d")
    return m.groupby("fecha", as_index=False).last()[["fecha", "modelo", "mercado", "brecha", "umbral_alerta", "alerta"]]


def amplitud_tabla() -> pd.DataFrame:
    """Estudio de amplitud (v1.1): diferencia de pérdida frente a la ventana de la v1.0, por modelo y ventana."""
    filas = []
    for m, (clave, perdida) in {"M2 Poisson dinámico": ("m2", "nll"), "M1 LSTM": ("m1", "nll"),
                                "M3 Random Forest": ("m3", "log_loss")}.items():
        q = db.leer(f"select * from estudio_{clave}_ventanas_partidos")
        base = str(config.BASE_V10[m.split()[0]])
        semillas = amplitud.ruido_semillas(q) if clave == "m1" else None
        t, elegida = amplitud.regla(q, base, [c for c in amplitud.VENTANAS if c != base], perdida, semillas=semillas)
        for r in t.itertuples():
            filas.append({"modelo": m, "ventana": amplitud.ETIQUETAS[r.config], "orden": list(amplitud.VENTANAS).index(r.config),
                          "perdida": "NLL del marcador" if perdida == "nll" else "Log-loss", "es_base": r.config == base,
                          "diferencia": 0.0 if r.config == base else r.dif_vs_base, "p": None if r.config == base else r.p_dm,
                          "elegida": r.config == elegida})
    return pd.DataFrame(filas)


def partidos() -> pd.DataFrame:
    """Partidos de la prueba 2025/26 y de la temporada en vivo 2026/27, con el modelo de decisión y el mercado."""
    conf = db.leer("select * from configuracion_decision").iloc[0]
    p = db.partidos()
    p = p[p.temporada >= config.TEMP_PRUEBA]
    pr = db.pronosticos([conf["modelo"], "mercado_b365_shin"])
    mod = pr[pr.modelo == conf["modelo"]].set_index("partido_id")[["p_l", "p_e", "p_v"]]
    mer = pr[pr.modelo == "mercado_b365_shin"].set_index("partido_id")[["p_l", "p_e", "p_v"]].add_prefix("mercado_")
    cu = db.leer("select partido_id, b365_l, b365_e, b365_v from cuotas").set_index("partido_id")
    q = p.set_index("partido_id").join(mod, how="inner").join(mer, how="inner").join(cu, how="left").reset_index()
    prob = q[["p_l", "p_e", "p_v"]].to_numpy()
    cuotas = q[["b365_l", "b365_e", "b365_v"]].to_numpy()
    ventaja = prob * cuotas - 1
    k = np.nanargmax(np.where(np.isnan(ventaja), -np.inf, ventaja), axis=1)
    q["mejor_ventaja"] = ventaja[np.arange(len(q)), k]
    q["resultado_ventaja"] = np.array(["Local", "Empate", "Visita"])[k]
    q["sugerencia"] = np.where(bool(conf["apostar"]) & (q["mejor_ventaja"] >= conf["umbral"]),
                               "Apostar a " + q["resultado_ventaja"].str.lower(), "No apostar")
    q["rps_modelo"] = _rps(q)
    q["rps_mercado"] = _rps(q, ("mercado_p_l", "mercado_p_e", "mercado_p_v"))
    q["resultado"] = q["y"].map({2: "Local", 1: "Empate", 0: "Visita"})
    q["marcador"] = q["goles_local"].astype(int).astype(str) + "–" + q["goles_visita"].astype(int).astype(str)
    q["liga"] = q["liga"].map(LIGAS)
    q["temporada"] = q["temporada"].map(_temp)
    q["fecha"] = q["fecha"].dt.strftime("%Y-%m-%d")
    q = q.rename(columns={"local": "local", "visita": "visita"})
    cols = ["partido_id", "temporada", "fecha", "liga", "local", "visita", "marcador", "resultado", "p_l", "p_e", "p_v",
            "mercado_p_l", "mercado_p_e", "mercado_p_v", "b365_l", "b365_e", "b365_v", "mejor_ventaja",
            "resultado_ventaja", "sugerencia", "rps_modelo", "rps_mercado"]
    return q[cols].sort_values(["fecha", "partido_id"], ascending=[False, True])


def temporada_vivo() -> pd.DataFrame:
    """RPS de cada modelo y del mercado en los partidos jugados de la temporada en vivo 2026/27."""
    p = db.partidos()
    p = p[p.temporada == config.TEMP_VIVO]
    pron = db.pronosticos(list(NOMBRES))
    filas = []
    for m in NOMBRES:
        q = pron[pron.modelo == m].merge(p[["partido_id", "y"]], on="partido_id")
        filas.append({"modelo": NOMBRES[m], "rol": ROL[m], "partidos": len(q), "rps": _rps(q).mean()})
    t = pd.DataFrame(filas)
    t["brecha_mercado"] = t["rps"] - t.loc[t.modelo == NOMBRES["mercado_b365_shin"], "rps"].iloc[0]
    return t.sort_values("rps")


TABLAS = {
    "resumen_datos": (resumen_datos, "partidos (notebook 01)"),
    "metricas_modelos": (metricas_modelos, "metricas (notebook 06)"),
    "brecha_temporada": (brecha_temporada, "estudio_m1_oos, estudio_m2_oos, estudio_m3_oos y pronosticos del mercado (notebook 06)"),
    "por_liga": (por_liga, "pronosticos y partidos (notebooks 02 a 06)"),
    "hipotesis": (hipotesis, "pruebas_hipotesis y prueba_inclusion (notebook 06)"),
    "decision": (decision, "decision_validacion (notebook 06)"),
    "regla_backtest": (regla_backtest, "backtest_regla (notebook 06)"),
    "regla_resumen": (regla_resumen, "backtest_regla (notebook 06)"),
    "ventaja_realizada": (ventaja_realizada, "estudio_*_oos y cuotas (notebook 06)"),
    "banca_prueba": (banca_prueba, "curva_banca (notebook 06)"),
    "monitoreo": (monitoreo, "monitoreo (notebook 06)"),
    "amplitud": (amplitud_tabla, "estudio_m1/m2/m3_ventanas_partidos (notebooks 03 a 05)"),
    "partidos": (partidos, "partidos, pronosticos y cuotas (columnas; el tablero las convierte en filas)"),
    "temporada_vivo": (temporada_vivo, "pronosticos y partidos (temporada 2026/27)"),
}


COLUMNAR = {"partidos"}  # tablas grandes: columnas y una lista por partido, para que el archivo pese menos
DECIMALES = {"p_l": 3, "p_e": 3, "p_v": 3, "mercado_p_l": 3, "mercado_p_e": 3, "mercado_p_v": 3,
             "b365_l": 2, "b365_e": 2, "b365_v": 2, "mejor_ventaja": 3, "rps_modelo": 4, "rps_mercado": 4}


def _limpiar(v, decimales: int = 6):
    if isinstance(v, (np.bool_, bool)):
        return bool(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return None if math.isnan(v) else round(float(v), decimales)
    return v


def exportar(salida=SALIDA) -> pd.DataFrame:
    """Escribe cada tabla como JSON {rows, meta}; meta lleva el código que la generó y su entrada."""
    salida.mkdir(parents=True, exist_ok=True)
    hoy = dt.date.today().isoformat()
    resumen = []
    for nombre, (fn, entrada) in TABLAS.items():
        t = fn()
        meta = [{"label": f"predictor/tablero.py · {fn.__name__}", "value": inspect.getsource(fn), "type": "code", "lang": "python"},
                {"label": "Entrada", "value": f"data/predictor.duckdb: {entrada}"},
                {"label": "Generado", "value": hoy}]
        if nombre in COLUMNAR:
            cols = list(t.columns)
            datos = [[_limpiar(v, DECIMALES.get(c, 6)) for c, v in zip(cols, fila)] for fila in t.itertuples(index=False)]
            contenido = {"columns": cols, "data": datos, "meta": meta}
        else:
            contenido = {"rows": [{k: _limpiar(v) for k, v in fila.items()} for fila in t.to_dict(orient="records")], "meta": meta}
        (salida / f"{nombre}.json").write_text(json.dumps(contenido, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        resumen.append({"tabla": nombre, "filas": len(t), "kb": round((salida / f"{nombre}.json").stat().st_size / 1024, 1)})
    return pd.DataFrame(resumen)


def leer(nombre: str, carpeta=SALIDA) -> tuple[pd.DataFrame, list[dict]]:
    """Carga una tabla exportada por ``exportar()``: devuelve sus filas y su ``meta`` (código y entrada)."""
    contenido = json.loads((carpeta / f"{nombre}.json").read_text(encoding="utf-8"))
    if "columns" in contenido:
        tabla = pd.DataFrame(contenido["data"], columns=contenido["columns"])
    else:
        tabla = pd.DataFrame(contenido["rows"])
    return tabla, contenido.get("meta", [])
