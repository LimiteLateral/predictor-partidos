"""Métricas de pronóstico y pruebas estadísticas.

Convención: las probabilidades son matrices (n, 3) en orden (local, empate, visita)
y el resultado ``y`` vale 2 (local), 1 (empate) o 0 (visita).
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def one_hot(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    return np.column_stack([y == 2, y == 1, y == 0]).astype(float)


def rps(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Ranked Probability Score por partido (Constantinou y Fenton, 2012). Menor es mejor."""
    p = np.asarray(p, float)
    o = one_hot(y)
    cp, co = np.cumsum(p, axis=1)[:, :2], np.cumsum(o, axis=1)[:, :2]
    return 0.5 * ((cp - co) ** 2).sum(axis=1)


def log_loss(p: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    p = np.asarray(p, float)
    idx = np.where(np.asarray(y) == 2, 0, np.where(np.asarray(y) == 1, 1, 2))
    return -np.log(np.clip(p[np.arange(len(p)), idx], eps, 1))


def diebold_mariano(perdida_a: np.ndarray, perdida_b: np.ndarray) -> dict:
    """Prueba de Diebold y Mariano (1995) para pronósticos un paso adelante.

    H1 unilateral: el modelo A tiene menor pérdida esperada que B.
    Devuelve la diferencia media (A - B), el estadístico y el valor p unilateral.
    """
    d = np.asarray(perdida_a) - np.asarray(perdida_b)
    d = d[~np.isnan(d)]
    n = len(d)
    se = d.std(ddof=1) / np.sqrt(n)
    t = d.mean() / se if se > 0 else 0.0  # pronósticos idénticos: no hay evidencia en ningún sentido
    return {"n": n, "dif_media": d.mean(), "estadistico": t, "p_unilateral": stats.norm.cdf(t)}


def bootstrap_media(x: np.ndarray, n_boot: int = 5000, semilla: int = 0, nivel: float = 0.95) -> tuple:
    rng = np.random.default_rng(semilla)
    x = np.asarray(x, float)
    medias = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    a = (1 - nivel) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def tabla_calibracion(p: np.ndarray, y: np.ndarray, bins: int = 10) -> list[dict]:
    """Probabilidad media pronosticada frente a frecuencia observada, por resultado."""
    o = one_hot(y)
    filas = []
    for k, nombre in enumerate(["local", "empate", "visita"]):
        cortes = np.quantile(p[:, k], np.linspace(0, 1, bins + 1))
        grupo = np.clip(np.searchsorted(cortes, p[:, k], side="right") - 1, 0, bins - 1)
        for g in range(bins):
            m = grupo == g
            if m.sum():
                filas.append({"resultado": nombre, "tramo": g, "p_media": p[m, k].mean(),
                              "frecuencia": o[m, k].mean(), "n": int(m.sum())})
    return filas
