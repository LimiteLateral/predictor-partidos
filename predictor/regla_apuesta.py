"""Regla de apuesta: cuándo la validación justifica apostar (v1.2).

Regla actual (v1.0, "R0"). En la temporada de validación se simulan las apuestas con 8 umbrales de
ventaja (ventaja = p × cuota − 1), se elige el umbral con mayor banca final (un cuarto de Kelly, tope
de 2%, al menos 100 apuestas) y se apuesta si esa banca termina sobre 100.

Regla estricta ("R1"). Además de lo anterior, exige dos condiciones con respaldo teórico:

A. **El modelo pronostica mejor que el mercado** (log-loss menor que el del mercado sin margen, prueba de
   Diebold–Mariano unilateral, p < 0,10). Kelly (1956) y Cover y Thomas (2006, cap. 6): con cuotas
   justas, la tasa de crecimiento de quien apuesta en proporción a sus probabilidades p̂ contra una casa
   con probabilidades q es W = D(p‖q) − D(p‖p̂), la diferencia entre lo lejos que está la casa de la
   verdad y lo lejos que está el apostador. En esperanza, W = log-loss del mercado − log-loss del modelo:
   solo se gana si el modelo pronostica mejor que la casa, y el margen de la casa resta además log(1 + m).

B. **La ganancia de validación no se explica por haber elegido el mejor de 8 umbrales** (Reality Check de
   White, 2000, p < 0,10). Si se prueban varias reglas con los mismos datos, la mejor parece buena aunque
   ninguna lo sea; el Reality Check compara su ganancia con la distribución del máximo bajo la hipótesis
   de que ninguna regla gana dinero (bootstrap por ventanas de decisión).

Se exigen ambas: A es la condición de la teoría para que exista ventaja; B, que la ganancia observada
no sea azar de la selección. La maldición del optimizador (Smith y Winkler, 2006) explica por qué fallan
las apuestas de umbral alto con un modelo peor que el mercado: elegir los resultados con mayor ventaja
estimada elige, sobre todo, los mayores errores del modelo.

La prueba de la regla es un backtest con origen móvil: para cada temporada de apuesta s (2016/17 a
2024/25), la regla decide con la temporada s − 1 y se aplica en s, con pronósticos fuera de muestra
de la configuración final de cada modelo. La prueba 2025/26 no participa: ya se había visto.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import amplitud, config, db, decision, metricas

UMBRALES = (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20)
MIN_APUESTAS = 100
ALFA = 0.10
ORIGENES_OOS = tuple(range(2015, 2025))   # temporadas con pronóstico fuera de muestra
SEMILLAS_OOS = (2026, 2027, 2028)
MODELOS = ("M1_lstm", "M2_poisson_dinamico", "M3_random_forest", "fusion_tardia")


# ------------------------------------------------------------------ pronósticos fuera de muestra
def _espec(configuracion: str, extra: dict | None = None) -> dict:
    """Especificación del estudio a partir del nombre guardado ('10p ensamble', '5+Fisher', '10')."""
    nombre = configuracion.replace(" ensamble", "")
    base, *mejoras = nombre.split("+")
    e = dict(amplitud.VENTANAS[base])
    if "Fisher" in mejoras:
        e["escala"] = 1.0
    if "impulso" in mejoras:
        e["impulso"] = True
    for k in ("ordinal", "pi"):
        if k in mejoras:
            e[k] = True
    e.update(extra or {})
    return e


def especificaciones() -> dict:
    """Configuración final de cada modelo, leída de modelos/*.json."""
    leer = lambda f: json.loads((config.MODELOS / f).read_text())
    m1, m2, m3 = leer("lstm_memoria.json"), leer("poisson_dinamico.json"), leer("random_forest.json")
    return {"M1": {"final": _espec(m1["configuracion"])}, "M2": {"final": _espec(m2["configuracion"])},
            "M3": {"final": _espec(m3["configuracion"], m3.get("variante"))}}


def pronosticos_oos(p: pd.DataFrame, X: pd.DataFrame, mejor: dict, recalcular: bool = False) -> pd.DataFrame:
    """Pronósticos fuera de muestra 2015/16–2024/25 de la configuración final de cada modelo.

    Cada temporada se pronostica con el modelo re-estimado solo con temporadas anteriores (mismo
    protocolo que el estudio de amplitud). M1 es el ensamble de 3 semillas; la fusión, el promedio.
    """
    esp = especificaciones()
    org = list(ORIGENES_OOS)
    mejor_txt = {k: str(v) for k, v in mejor.items() if k in ("max_features", "min_samples_leaf", "n_corto")}
    _, q2 = amplitud.con_cache("m2_oos", amplitud.firma("M2", esp["M2"], org),
                               lambda: amplitud.estudio_m2(p, esp["M2"], org), recalcular)
    _, q3 = amplitud.con_cache("m3_oos", amplitud.firma("M3", esp["M3"], org, mejor=mejor_txt),
                               lambda: amplitud.estudio_rf(X, mejor, esp["M3"], org), recalcular)
    _, q1 = amplitud.con_cache("m1_oos", amplitud.firma("M1", esp["M1"], org, semillas=list(SEMILLAS_OOS)),
                               lambda: amplitud.estudio_m1(p, esp["M1"], org, SEMILLAS_OOS), recalcular)
    q1 = amplitud.ensamble_m1(q1, "final")
    cols = ["origen", "partido_id", "p_l", "p_e", "p_v"]
    out = pd.concat([q1[cols].assign(modelo="M1_lstm"), q2[cols].assign(modelo="M2_poisson_dinamico"),
                     q3[cols].assign(modelo="M3_random_forest")], ignore_index=True)
    fus = out.groupby(["origen", "partido_id"], as_index=False)[["p_l", "p_e", "p_v"]].mean().assign(modelo="fusion_tardia")
    return pd.concat([out, fus], ignore_index=True).rename(columns={"origen": "temporada"})


# ------------------------------------------------------------------ piezas de la regla
def _tabla_temporada(oos: pd.DataFrame, base: pd.DataFrame, modelo: str, temporada: int) -> pd.DataFrame:
    """Partidos de una temporada con pronóstico del modelo, del mercado y cuotas Bet365."""
    q = oos[(oos.modelo == modelo) & (oos.temporada == temporada)].merge(base, on="partido_id", how="inner")
    return q.sort_values(["ventana", "partido_id"]).reset_index(drop=True)


def simular(q: pd.DataFrame, umbral: float) -> pd.DataFrame:
    a = decision.elegir_apuestas(q[["p_l", "p_e", "p_v"]].to_numpy(), q[["b365_l", "b365_e", "b365_v"]].to_numpy(), umbral)
    a = decision.liquidar(a, q["y"].to_numpy())
    for c in ["partido_id", "ventana", "fecha"]:
        a[c] = q[c].to_numpy()
    return a


def _banca(a: pd.DataFrame) -> float:
    curva = decision.curva_kelly(a)
    return float(curva["banca"].iloc[-1]) if len(curva) else 100.0


def regla_actual(q: pd.DataFrame) -> tuple[pd.DataFrame, float, bool, np.ndarray]:
    """R0 sobre la temporada de validación: tabla por umbral, umbral elegido, si apuesta y ganancias por umbral."""
    filas, ganancias = [], np.zeros((len(q), len(UMBRALES)))
    for k, u in enumerate(UMBRALES):
        a = simular(q, u)
        ganancias[:, k] = np.where(a["apuesta"], a["ganancia"], 0.0)
        filas.append({"umbral": u, **decision.resumen(a), "banca_final_kelly": _banca(a)})
    t = pd.DataFrame(filas)
    validos = t[t.apuestas >= MIN_APUESTAS]
    if len(validos) == 0:
        validos = t[t.apuestas > 0]
    if len(validos) == 0:
        return t, float("nan"), False, ganancias
    umbral = float(validos.sort_values("banca_final_kelly", ascending=False).iloc[0]["umbral"])
    return t, umbral, bool(validos.banca_final_kelly.max() > 100), ganancias


def superioridad(q: pd.DataFrame) -> dict:
    """Condición A: log-loss del modelo menor que el del mercado (Diebold–Mariano unilateral)."""
    ll_mod = metricas.log_loss(q[["p_l", "p_e", "p_v"]].to_numpy(), q["y"].to_numpy())
    ll_mer = metricas.log_loss(q[["m_l", "m_e", "m_v"]].to_numpy(), q["y"].to_numpy())
    dm = metricas.diebold_mariano(ll_mod, ll_mer)
    return {"crecimiento_teorico": float(ll_mer.mean() - ll_mod.mean()), "p_superioridad": float(dm["p_unilateral"])}


def reality_check(ganancias: np.ndarray, bloques: np.ndarray, B: int = 2000, semilla: int = config.SEMILLA) -> float:
    """Reality Check de White (2000) para H0: ningún umbral tiene ganancia esperada positiva.

    ``ganancias``: ganancia con apuesta fija por partido (0 si no se apuesta), una columna por umbral.
    Bootstrap por bloques (ventanas de decisión), porque los partidos de una misma fecha no son
    independientes del todo. Estadístico: máximo sobre umbrales de √n veces la ganancia media.
    """
    n = len(ganancias)
    media = ganancias.mean(axis=0)
    v = np.sqrt(n) * media.max()
    ids, inv = np.unique(bloques, return_inverse=True)
    suma_bloque = np.zeros((len(ids), ganancias.shape[1]))
    np.add.at(suma_bloque, inv, ganancias)
    tam = np.bincount(inv).astype(float)
    rng = np.random.default_rng(semilla)
    vb = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, len(ids), len(ids))
        m_b = suma_bloque[idx].sum(axis=0) / tam[idx].sum()
        vb[b] = np.sqrt(n) * (m_b - media).max()
    return float((1 + (vb >= v).sum()) / (1 + B))


def decidir(q_val: pd.DataFrame) -> dict:
    """Aplica R0 y R1 a una temporada de validación."""
    tabla, umbral, apostar_r0, ganancias = regla_actual(q_val)
    sup = superioridad(q_val)
    p_rc = reality_check(ganancias, q_val["ventana"].to_numpy())
    cond_a, cond_b = sup["p_superioridad"] < ALFA, p_rc < ALFA
    return {"umbral": umbral, "apostar_r0": apostar_r0, **sup, "cond_a": bool(cond_a), "p_reality_check": p_rc,
            "cond_b": bool(cond_b), "apostar_r1": bool(apostar_r0 and cond_a and cond_b), "tabla": tabla}


# ------------------------------------------------------------------ backtest
def base_partidos() -> pd.DataFrame:
    """Resultado, ventana, cuotas Bet365 y probabilidades del mercado (Shin) por partido."""
    p = db.partidos()[["partido_id", "temporada", "ventana", "fecha", "y"]]
    cu = db.leer("select partido_id, b365_l, b365_e, b365_v from cuotas")
    mer = db.leer("select partido_id, p_l as m_l, p_e as m_e, p_v as m_v from pronosticos where modelo = 'mercado_b365_shin'")
    return p.merge(cu, on="partido_id").merge(mer, on="partido_id").dropna(subset=["b365_l", "b365_e", "b365_v", "m_l"])


def backtest(oos: pd.DataFrame, temporadas=range(2016, 2025)) -> pd.DataFrame:
    """Para cada temporada de apuesta s: elige con s − 1 (R0 y R1) y liquida s con el umbral elegido.

    Procedimientos: 'producción' (modelo con menor RPS en s − 1, como el notebook 06) y cada modelo fijo.
    Cada temporada empieza con una banca de 100 (un cuarto de Kelly, tope de 2%).
    """
    base = base_partidos()
    filas = []
    for s in temporadas:
        rps_val = {}
        for m in MODELOS:
            qv = _tabla_temporada(oos, base, m, s - 1)
            rps_val[m] = metricas.rps(qv[["p_l", "p_e", "p_v"]].to_numpy(), qv["y"].to_numpy()).mean()
        elegido = min(rps_val, key=rps_val.get)
        for proc in ("producción",) + MODELOS:
            m = elegido if proc == "producción" else proc
            d = decidir(_tabla_temporada(oos, base, m, s - 1))
            qs = _tabla_temporada(oos, base, m, s)
            fila = {"procedimiento": proc, "modelo": m, "temporada": s, **{k: v for k, v in d.items() if k != "tabla"}}
            if np.isnan(d["umbral"]):
                res, banca = decision.resumen(simular(qs, np.inf)), 100.0
            else:
                a = simular(qs, d["umbral"])
                res, banca = decision.resumen(a), _banca(a)
            fila.update({"apuestas_si_apuesta": res["apuestas"], "ganancia_si_apuesta": res["ganancia"],
                         "roi_si_apuesta": res["roi"], "banca_si_apuesta": banca})
            for r in ("r0", "r1"):
                juega = fila[f"apostar_{r}"]
                fila[f"ganancia_{r}"] = res["ganancia"] if juega else 0.0
                fila[f"apuestas_{r}"] = res["apuestas"] if juega else 0
                fila[f"log_banca_{r}"] = float(np.log(banca / 100)) if juega else 0.0
            filas.append(fila)
    return pd.DataFrame(filas)


def resumen_backtest(bt: pd.DataFrame) -> pd.DataFrame:
    """Totales por procedimiento: temporadas apostadas, apuestas, ganancia y crecimiento de la banca."""
    g = bt.groupby("procedimiento", sort=False)
    out = pd.DataFrame({
        "temporadas_que_apuesta_r0": g["apostar_r0"].sum(), "apuestas_r0": g["apuestas_r0"].sum(),
        "ganancia_r0": g["ganancia_r0"].sum(), "crecimiento_log_r0": g["log_banca_r0"].sum(),
        "temporadas_que_apuesta_r1": g["apostar_r1"].sum(), "apuestas_r1": g["apuestas_r1"].sum(),
        "ganancia_r1": g["ganancia_r1"].sum(), "crecimiento_log_r1": g["log_banca_r1"].sum()})
    out["roi_r0"] = out["ganancia_r0"] / out["apuestas_r0"].replace(0, np.nan)
    out["roi_r1"] = out["ganancia_r1"] / out["apuestas_r1"].replace(0, np.nan)
    return out


def curva_ventaja(oos: pd.DataFrame, temporadas=ORIGENES_OOS, cortes=(0, 0.05, 0.10, 0.20, 0.40, np.inf)) -> pd.DataFrame:
    """Maldición del optimizador: ventaja estimada frente a ganancia realizada, por tramo de ventaja."""
    base = base_partidos()
    filas = []
    for m in MODELOS:
        q = oos[(oos.modelo == m) & oos.temporada.isin(list(temporadas))].merge(base, on="partido_id")
        a = decision.liquidar(simular(q, -np.inf), q["y"].to_numpy())
        a["tramo"] = pd.cut(a["ventaja"], list(cortes), right=False)
        t = a[a["ventaja"] >= 0].groupby("tramo", observed=True).agg(
            apuestas=("ganancia", "size"), ventaja_estimada=("ventaja", "mean"), roi_realizado=("ganancia", "mean"),
            cuota_media=("cuota", "mean"))
        filas.append(t.reset_index().assign(modelo=m))
    return pd.concat(filas, ignore_index=True)
