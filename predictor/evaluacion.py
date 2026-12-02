"""Evaluación: métricas por temporada, pruebas de hipótesis y prueba de inclusión."""
from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.miscmodels.ordinal_model import OrderedModel

from . import metricas

COLS = ["p_l", "p_e", "p_v"]


def unir(pron: pd.DataFrame, partidos: pd.DataFrame, modelos: list[str]) -> pd.DataFrame:
    """Tabla ancha con las probabilidades de cada modelo para los partidos que todos pronostican."""
    base = partidos[["partido_id", "temporada", "liga", "ventana", "fecha", "y"]]
    for m in modelos:
        q = pron[pron["modelo"] == m][["partido_id"] + COLS].rename(columns={c: f"{c}__{m}" for c in COLS})
        base = base.merge(q, on="partido_id", how="inner")
    return base


def matriz(df: pd.DataFrame, modelo: str) -> np.ndarray:
    return df[[f"{c}__{modelo}" for c in COLS]].to_numpy()


def tabla_metricas(df: pd.DataFrame, modelos: list[str], temporadas: list[int]) -> pd.DataFrame:
    filas = []
    for t in temporadas:
        q = df[df["temporada"] == t]
        for m in modelos:
            pr = matriz(q, m)
            filas.append({"temporada": t, "modelo": m, "partidos": len(q),
                          "rps": metricas.rps(pr, q["y"]).mean(), "log_loss": metricas.log_loss(pr, q["y"]).mean()})
    return pd.DataFrame(filas)


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acum = 0.0
    for k, i in enumerate(orden):
        acum = max(acum, (m - k) * p[i])
        ajust[i] = min(acum, 1.0)
    return ajust


def pruebas_dm(df: pd.DataFrame, comparaciones: list[tuple[str, str, str]], temporada: int) -> pd.DataFrame:
    """comparaciones: (hipótesis, modelo A, modelo B); H1 unilateral: RPS de A menor que el de B."""
    q = df[df["temporada"] == temporada]
    filas = []
    for h, a, b in comparaciones:
        r = metricas.diebold_mariano(metricas.rps(matriz(q, a), q["y"]), metricas.rps(matriz(q, b), q["y"]))
        filas.append({"hipotesis": h, "modelo_a": a, "modelo_b": b, "temporada": temporada, **r})
    out = pd.DataFrame(filas)
    out["p_holm"] = np.nan
    for h, g in out.groupby("hipotesis"):
        out.loc[g.index, "p_holm"] = holm(g["p_unilateral"].to_numpy())
    return out


def fuerza(p: np.ndarray) -> np.ndarray:
    """Índice de fuerza relativa log(p_local / p_visita)."""
    return np.log(np.clip(p[:, 0], 1e-6, 1) / np.clip(p[:, 2], 1e-6, 1))


def prueba_inclusion(y: np.ndarray, p_mercado: np.ndarray, p_modelo: np.ndarray) -> dict:
    """Prueba de inclusión (Fair y Shiller, 1990) con un logit ordinal.

    Resultado ordenado (visita < empate < local) sobre la fuerza implícita del
    mercado y la del modelo. Si el coeficiente del modelo es positivo, el modelo
    tiene información que el precio no incorpora.
    """
    X = pd.DataFrame({"mercado": fuerza(p_mercado), "modelo": fuerza(p_modelo)})
    yy = pd.Series(pd.Categorical(np.asarray(y), categories=[0, 1, 2], ordered=True))
    res = OrderedModel(yy, X, distr="logit").fit(method="bfgs", disp=False, maxiter=500)
    b, se = res.params["modelo"], res.bse["modelo"]
    from scipy.stats import norm
    return {"coef_mercado": float(res.params["mercado"]), "coef_modelo": float(b), "ee_modelo": float(se),
            "z": float(b / se), "p_unilateral": float(1 - norm.cdf(b / se)), "n": int(len(y))}
