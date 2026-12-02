"""Elo propio con logit ordinal (Hvattum y Arntzen, 2010): línea base.

El Elo se recalcula desde 2000/01 con los resultados de la base, porque desde
junio de 2025 el Elo de la base ya no viene de ClubElo (es provisional).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit


def elo_historico(p: pd.DataFrame, k: float = 20.0, ventaja: float = 60.0, inicial: float = 1500.0) -> pd.DataFrame:
    """Elo antes de cada partido. Todos los partidos de una ventana usan el Elo previo a la ventana.

    Un ascendido entra con el Elo medio de los equipos que dejaron su liga esa
    temporada, lo que mantiene estable la media de la liga.
    """
    p = p.sort_values(["ventana", "fecha", "partido_id"])
    n_eq = int(max(p["id_local"].max(), p["id_visita"].max()) + 1)
    r = np.full(n_eq, inicial)
    visto = np.zeros(n_eq, bool)
    pre_l = np.empty(len(p))
    pre_v = np.empty(len(p))

    # equipos que salen de cada liga-temporada (para el valor inicial del ascendido)
    plantel = (pd.concat([p[["liga", "temporada", "id_local"]].set_axis(["liga", "temporada", "e"], axis=1),
                          p[["liga", "temporada", "id_visita"]].set_axis(["liga", "temporada", "e"], axis=1)])
               .drop_duplicates().groupby(["liga", "temporada"])["e"].apply(set).to_dict())
    inicializados = set()

    idx = p.index.to_numpy()
    liga = p["liga"].to_numpy(); temp = p["temporada"].to_numpy(); ven = p["ventana"].to_numpy()
    il = p["id_local"].to_numpy(); iv = p["id_visita"].to_numpy()
    gl = p["goles_local"].to_numpy(); gv = p["goles_visita"].to_numpy()

    i = 0
    n = len(p)
    while i < n:
        j = i
        while j < n and ven[j] == ven[i]:
            j += 1
        # 1) inicializar ascendidos y guardar Elo previo de toda la ventana
        for m in range(i, j):
            for e in (il[m], iv[m]):
                clave = (liga[m], temp[m], e)
                if clave in inicializados:
                    continue
                inicializados.add(clave)
                previos = plantel.get((liga[m], temp[m] - 1))
                if previos is not None and e not in previos:
                    salen = previos - plantel[(liga[m], temp[m])]
                    r[e] = np.mean([r[s] for s in salen]) if salen else inicial
                elif not visto[e] and previos is None:
                    r[e] = inicial
                visto[e] = True
            pre_l[m], pre_v[m] = r[il[m]], r[iv[m]]
        # 2) actualizar con los resultados de la ventana
        for m in range(i, j):
            esperado = 1.0 / (1.0 + 10 ** (-(pre_l[m] + ventaja - pre_v[m]) / 400))
            s = 1.0 if gl[m] > gv[m] else (0.5 if gl[m] == gv[m] else 0.0)
            r[il[m]] += k * (s - esperado)
            r[iv[m]] -= k * (s - esperado)
        i = j
    return pd.DataFrame({"elo_local": pre_l, "elo_visita": pre_v}, index=idx).reindex(p.index)


class LogitOrdinal:
    """P(visita) = σ(c1 − b·x); P(visita o empate) = σ(c2 − b·x), con x en cientos de puntos."""

    def fit(self, x: np.ndarray, y: np.ndarray):
        x = np.asarray(x, float) / 100.0
        y = np.asarray(y)

        def nll(t):
            b, c1, d = t
            c2 = c1 + np.exp(d)
            f1, f2 = expit(c1 - b * x), expit(c2 - b * x)
            pr = np.where(y == 0, f1, np.where(y == 1, f2 - f1, 1 - f2))
            return -np.log(np.clip(pr, 1e-12, 1)).sum()

        self.t_ = minimize(nll, x0=np.array([0.5, -1.0, 0.0]), method="BFGS").x
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        b, c1, d = self.t_
        x = np.asarray(x, float) / 100.0
        f1, f2 = expit(c1 - b * x), expit(c1 + np.exp(d) - b * x)
        return np.column_stack([1 - f2, f2 - f1, f1])  # (local, empate, visita)
