"""Capa de decisión: predecir y luego optimizar (clase 11).

Pasos por partido:
1. Probabilidad del modelo p para local, empate y visita.
2. Cuota pre-cierre o (Bet365; la máxima solo como sensibilidad).
3. Ventaja = p × o − 1 para cada resultado.
4. Filtro: se apuesta al resultado con mayor ventaja si supera el umbral τ.
5. Monto: un cuarto de Kelly, con tope de 2% de la banca. Las pruebas usan
   apuesta fija; Kelly solo dibuja la curva de banca.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RESULTADOS = np.array(["local", "empate", "visita"])


def elegir_apuestas(prob: np.ndarray, cuotas: np.ndarray, umbral: float) -> pd.DataFrame:
    prob = np.asarray(prob, float)
    cuotas = np.asarray(cuotas, float)
    ventaja = prob * cuotas - 1
    ventaja = np.where(np.isnan(ventaja), -np.inf, ventaja)
    k = ventaja.argmax(axis=1)
    v = ventaja[np.arange(len(k)), k]
    return pd.DataFrame({"apuesta": v >= umbral, "resultado_apostado": k, "ventaja": v,
                         "p": prob[np.arange(len(k)), k], "cuota": cuotas[np.arange(len(k)), k]})


def liquidar(apuestas: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Ganancia con apuesta fija de 1 unidad. y: 2 local, 1 empate, 0 visita."""
    real = np.where(np.asarray(y) == 2, 0, np.where(np.asarray(y) == 1, 1, 2))
    out = apuestas.copy()
    out["gana"] = out["resultado_apostado"].to_numpy() == real
    out["ganancia"] = np.where(out["gana"], out["cuota"] - 1, -1.0)
    return out


def curva_kelly(apuestas: pd.DataFrame, fraccion: float = 0.25, tope: float = 0.02, banca0: float = 100.0) -> pd.DataFrame:
    """Banca con un cuarto de Kelly y tope de 2%; las apuestas de una ventana se fijan con la banca previa."""
    a = apuestas[apuestas["apuesta"]].sort_values(["ventana", "partido_id"])
    banca = banca0
    filas = []
    for ven, g in a.groupby("ventana", sort=True):
        f = fraccion * (g["p"] * g["cuota"] - 1) / (g["cuota"] - 1)
        f = f.clip(lower=0, upper=tope)
        monto = f * banca
        resultado = np.where(g["gana"], monto * (g["cuota"] - 1), -monto)
        banca = banca + resultado.sum()
        filas.append({"ventana": ven, "fecha": g["fecha"].max(), "apuestas": len(g), "banca": banca})
    return pd.DataFrame(filas)


def resumen(liquidadas: pd.DataFrame) -> dict:
    a = liquidadas[liquidadas["apuesta"]]
    if a.empty:
        return {"apuestas": 0, "roi": np.nan, "ganancia": 0.0, "acierto": np.nan, "cuota_media": np.nan}
    return {"apuestas": int(len(a)), "roi": float(a["ganancia"].mean()), "ganancia": float(a["ganancia"].sum()),
            "acierto": float(a["gana"].mean()), "cuota_media": float(a["cuota"].mean())}
