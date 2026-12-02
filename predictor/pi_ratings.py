"""Pi-ratings (Constantinou y Fenton, 2013): fuerza de local y de visita por equipo.

Cada equipo tiene un rating de local R_casa y uno de visita R_fuera (0 = equipo promedio).
El rating se traduce en una diferencia de goles esperada frente a un rival promedio:

    ĝ(R) = signo(R)·(b^(|R|/c) − 1),        con b = 10 y c = 3.

Para un partido, la diferencia esperada es ĝ_D = ĝ(R_casa del local) − ĝ(R_fuera de la visita).
Tras el partido, con la diferencia observada g_D y el error e = |g_D − ĝ_D|:

    ψ(e) = c·log10(1 + e)                     (rendimientos decrecientes: golear no vale el doble)
    local:  R_casa += λ·ψ_L ;  R_fuera += γ·λ·ψ_L
    visita: R_fuera += λ·ψ_V ;  R_casa += γ·λ·ψ_V

con ψ_L = +ψ(e) si el local superó lo esperado (−ψ(e) si no) y ψ_V = −ψ_L. λ es la tasa de
aprendizaje y γ cuánto de lo aprendido en una condición pasa a la otra. Se usan los valores
del artículo original (λ = 0,035, γ = 0,7) sin ajustarlos, para no sumar otra búsqueda sobre la
validación. En el Soccer Prediction Challenge 2017, el modelo ganador usó pi-ratings como
variables de un bosque de árboles potenciados (Hubáček et al., 2019).

Como el Elo del proyecto: todos los partidos de una ventana de decisión usan los ratings previos
a la ventana, y un ascendido entra con el promedio de los equipos que dejaron su liga.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LAMBDA = 0.035
GAMMA = 0.7
B, C = 10.0, 3.0


def esperado(r: np.ndarray | float) -> np.ndarray:
    r = np.asarray(r, float)
    return np.sign(r) * (B ** (np.abs(r) / C) - 1)


def pi_historico(p: pd.DataFrame, lam: float = LAMBDA, gamma: float = GAMMA) -> pd.DataFrame:
    """Pi-ratings antes de cada partido, con el índice de ``p``.

    Columnas: pi_casa_l (rating de local del local), pi_fuera_v (rating de visita de la visita)
    y pi_dif (diferencia de goles esperada ĝ_D).
    """
    p = p.sort_values(["ventana", "fecha", "partido_id"])
    n_eq = int(max(p["id_local"].max(), p["id_visita"].max()) + 1)
    casa = np.zeros(n_eq)
    fuera = np.zeros(n_eq)
    plantel = (pd.concat([p[["liga", "temporada", "id_local"]].set_axis(["liga", "temporada", "e"], axis=1),
                          p[["liga", "temporada", "id_visita"]].set_axis(["liga", "temporada", "e"], axis=1)])
               .drop_duplicates().groupby(["liga", "temporada"])["e"].apply(set).to_dict())
    inicializados = set()
    liga = p["liga"].to_numpy(); temp = p["temporada"].to_numpy(); ven = p["ventana"].to_numpy()
    il = p["id_local"].to_numpy(); iv = p["id_visita"].to_numpy()
    gd = (p["goles_local"] - p["goles_visita"]).to_numpy(float)
    pre_casa = np.empty(len(p)); pre_fuera = np.empty(len(p))

    i, n = 0, len(p)
    while i < n:
        j = i
        while j < n and ven[j] == ven[i]:
            j += 1
        for m in range(i, j):  # ascendidos y ratings previos a la ventana
            for e in (il[m], iv[m]):
                clave = (liga[m], temp[m], e)
                if clave in inicializados:
                    continue
                inicializados.add(clave)
                previos = plantel.get((liga[m], temp[m] - 1))
                if previos is not None and e not in previos:
                    salen = previos - plantel[(liga[m], temp[m])]
                    if salen:
                        casa[e] = np.mean([casa[s] for s in salen])
                        fuera[e] = np.mean([fuera[s] for s in salen])
            pre_casa[m], pre_fuera[m] = casa[il[m]], fuera[iv[m]]
        for m in range(i, j):  # actualización con los resultados de la ventana
            g_esp = esperado(pre_casa[m]) - esperado(pre_fuera[m])
            psi = C * np.log10(1 + abs(gd[m] - g_esp))
            psi_l = psi if gd[m] > g_esp else -psi
            psi_v = -psi_l
            casa[il[m]] += lam * psi_l
            fuera[il[m]] += gamma * lam * psi_l
            fuera[iv[m]] += lam * psi_v
            casa[iv[m]] += gamma * lam * psi_v
        i = j
    out = pd.DataFrame({"pi_casa_l": pre_casa, "pi_fuera_v": pre_fuera}, index=p.index)
    out["pi_dif"] = esperado(out["pi_casa_l"]) - esperado(out["pi_fuera_v"])
    return out.reindex(sorted(out.index))
