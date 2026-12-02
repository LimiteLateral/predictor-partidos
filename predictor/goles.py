"""Del par de goles esperados (λ local, λ visita) a probabilidades de local, empate y visita.

Se usa la corrección de Dixon y Coles (1997) para marcadores bajos con parámetro ρ.
"""
from __future__ import annotations

import numpy as np
from scipy.special import gammaln, logsumexp
from scipy.stats import poisson

from .config import MAX_GOLES


def matriz_marcadores(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """Matriz (n, G+1, G+1) con P(goles local = i, goles visita = j)."""
    g = np.arange(MAX_GOLES + 1)
    ph = poisson.pmf(g[None, :], np.asarray(lh)[:, None])
    pa = poisson.pmf(g[None, :], np.asarray(la)[:, None])
    m = ph[:, :, None] * pa[:, None, :]
    lh = np.asarray(lh); la = np.asarray(la)
    m[:, 0, 0] *= 1 - lh * la * rho
    m[:, 0, 1] *= 1 + lh * rho
    m[:, 1, 0] *= 1 + la * rho
    m[:, 1, 1] *= 1 - rho
    return m / m.sum(axis=(1, 2), keepdims=True)


def probabilidades_lev(lh: np.ndarray, la: np.ndarray, rho: float = 0.0) -> np.ndarray:
    """Probabilidades (local, empate, visita) sumando la matriz de marcadores."""
    m = matriz_marcadores(lh, la, rho)
    local = np.tril(np.ones((MAX_GOLES + 1, MAX_GOLES + 1)), -1)  # i > j
    pl = (m * local[None]).sum(axis=(1, 2))
    pe = np.trace(m, axis1=1, axis2=2)
    return np.column_stack([pl, pe, 1 - pl - pe])


def nll_dc(lh, la, rho, x, y) -> np.ndarray:
    """Log-verosimilitud negativa del marcador observado (x, y) con Poisson y corrección de Dixon–Coles.

    La corrección conserva la normalización, así que es una regla de puntaje propia.
    ``rho`` puede ser un escalar o un vector por partido.
    """
    lh, la, x, y = (np.asarray(v, float) for v in (lh, la, x, y))
    rho = np.broadcast_to(np.asarray(rho, float), lh.shape)
    tau = np.ones_like(lh)
    tau = np.where((x == 0) & (y == 0), 1 - lh * la * rho, tau)
    tau = np.where((x == 0) & (y == 1), 1 + lh * rho, tau)
    tau = np.where((x == 1) & (y == 0), 1 + la * rho, tau)
    tau = np.where((x == 1) & (y == 1), 1 - rho, tau)
    ll = np.log(np.clip(tau, 1e-10, None)) + x * np.log(lh) - lh - gammaln(x + 1) + y * np.log(la) - la - gammaln(y + 1)
    return -ll


def nll_mezcla(nlls: np.ndarray) -> np.ndarray:
    """NLL del promedio de K distribuciones de marcador (ensamble): −log((1/K)·Σ exp(−nll_k)).

    ``nlls`` tiene forma (K, n). Por la desigualdad de Jensen nunca supera la NLL media de los miembros.
    """
    nlls = np.asarray(nlls, float)
    return -(logsumexp(-nlls, axis=0) - np.log(nlls.shape[0]))
