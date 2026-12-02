"""Probabilidades implícitas en las cuotas.

Shin (1993) supone que una fracción z de las apuestas viene de apostadores con
información privilegiada; por eso el margen no se reparte en proporción, sino
que recae más sobre los resultados poco probables (sesgo favorito–improbable).
Implementación vectorizada por bisección, como en Štrumbelj (2014).
"""
from __future__ import annotations

import numpy as np


def proporcional(cuotas: np.ndarray) -> np.ndarray:
    pi = 1.0 / np.asarray(cuotas, float)
    return pi / pi.sum(axis=1, keepdims=True)


def _shin_p(pi: np.ndarray, z: np.ndarray) -> np.ndarray:
    b = pi.sum(axis=1, keepdims=True)
    z = z[:, None]
    return (np.sqrt(z ** 2 + 4 * (1 - z) * pi ** 2 / b) - z) / (2 * (1 - z))


def shin(cuotas: np.ndarray, iteraciones: int = 60) -> np.ndarray:
    """Probabilidades de Shin para una matriz (n, k) de cuotas decimales. Filas con NaN quedan NaN."""
    c = np.asarray(cuotas, float)
    out = np.full_like(c, np.nan)
    ok = ~np.isnan(c).any(axis=1)
    pi = 1.0 / c[ok]
    lo = np.zeros(ok.sum())
    hi = np.full(ok.sum(), 0.4)
    for _ in range(iteraciones):  # la suma de p decrece en z
        mid = (lo + hi) / 2
        s = _shin_p(pi, mid).sum(axis=1)
        lo = np.where(s > 1, mid, lo)
        hi = np.where(s > 1, hi, mid)
    p = _shin_p(pi, (lo + hi) / 2)
    out[ok] = p / p.sum(axis=1, keepdims=True)
    return out


def margen(cuotas: np.ndarray) -> np.ndarray:
    return (1.0 / np.asarray(cuotas, float)).sum(axis=1) - 1
