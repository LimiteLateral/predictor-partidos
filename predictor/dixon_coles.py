"""Dixon–Coles estático y con pesos temporales (controles), estimados con PyTorch.

log λ_local = γ + h + a_i − d_j ;  log λ_visita = γ + a_j − d_i
Verosimilitud de Poisson con corrección τ de marcadores bajos (ρ).

- Estático: se estima una vez con las 3 temporadas previas y queda fijo toda la temporada (κ = 0).
- Con pesos: se reestima en cada ventana con pesos exp(−ξ·días) (Dixon y Coles, 1997).

Ascendidos: una penalización los acerca al promedio de los equipos que
descendieron, que se estima en el mismo ajuste; un ascendido sin partidos en la
ventana toma exactamente ese promedio.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .goles import probabilidades_lev

torch.set_default_dtype(torch.float64)


def ajustar(datos: pd.DataFrame, equipos: list[int], ascendidos: list[int], descendidos: list[int],
            pesos: np.ndarray | None = None, ridge: float = 1.0, pen_asc: float = 5.0) -> dict:
    idx = {e: k for k, e in enumerate(equipos)}
    n = len(equipos)
    il = torch.tensor(datos["id_local"].map(idx).to_numpy())
    iv = torch.tensor(datos["id_visita"].map(idx).to_numpy())
    x = torch.tensor(datos["goles_local"].to_numpy(), dtype=torch.float64)
    y = torch.tensor(datos["goles_visita"].to_numpy(), dtype=torch.float64)
    w = torch.tensor(np.ones(len(datos)) if pesos is None else pesos)
    asc = torch.tensor([idx[e] for e in ascendidos if e in idx], dtype=torch.long)
    desc = torch.tensor([idx[e] for e in descendidos if e in idx], dtype=torch.long)

    a = torch.zeros(n, requires_grad=True)
    d = torch.zeros(n, requires_grad=True)
    g = torch.tensor(0.3, requires_grad=True)
    h = torch.tensor(0.25, requires_grad=True)
    r = torch.tensor(-0.05, requires_grad=True)
    opt = torch.optim.LBFGS([a, d, g, h, r], max_iter=300, line_search_fn="strong_wolfe")

    def perdida():
        opt.zero_grad()
        lh = torch.exp(g + h + a[il] - d[iv])
        la = torch.exp(g + a[iv] - d[il])
        rho = 0.2 * torch.tanh(r)
        tau = torch.ones_like(lh)
        tau = torch.where((x == 0) & (y == 0), 1 - lh * la * rho, tau)
        tau = torch.where((x == 0) & (y == 1), 1 + lh * rho, tau)
        tau = torch.where((x == 1) & (y == 0), 1 + la * rho, tau)
        tau = torch.where((x == 1) & (y == 1), 1 - rho, tau)
        ll = w * (torch.log(tau.clamp_min(1e-10)) + x * torch.log(lh) - lh + y * torch.log(la) - la)
        pen = ridge * (a.pow(2).sum() + d.pow(2).sum())
        if len(asc) and len(desc):
            pen = pen + pen_asc * ((a[asc] - a[desc].mean()).pow(2).sum() + (d[asc] - d[desc].mean()).pow(2).sum())
        obj = -ll.sum() + pen
        obj.backward()
        return obj

    opt.step(perdida)
    return {"idx": idx, "a": a.detach().numpy(), "d": d.detach().numpy(), "g": g.item(), "h": h.item(),
            "rho": (0.2 * torch.tanh(r)).item()}


def predecir(par: dict, partidos: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    il = partidos["id_local"].map(par["idx"]).to_numpy()
    iv = partidos["id_visita"].map(par["idx"]).to_numpy()
    lh = np.exp(par["g"] + par["h"] + par["a"][il] - par["d"][iv])
    la = np.exp(par["g"] + par["a"][iv] - par["d"][il])
    return probabilidades_lev(lh, la, par["rho"]), lh, la


def _contexto(p: pd.DataFrame, liga: str, temporada: int):
    actual = p[(p["liga"] == liga) & (p["temporada"] == temporada)]
    previa = p[(p["liga"] == liga) & (p["temporada"] == temporada - 1)]
    eq_act = set(actual["id_local"]) | set(actual["id_visita"])
    eq_prev = set(previa["id_local"]) | set(previa["id_visita"])
    return actual, sorted(eq_act - eq_prev), sorted(eq_prev - eq_act)


def pronosticar_estatico(p: pd.DataFrame, temporadas: list[int], n_previas: int = 3) -> pd.DataFrame:
    salida = []
    for temporada in temporadas:
        for liga in sorted(p["liga"].unique()):
            actual, asc, desc = _contexto(p, liga, temporada)
            if actual.empty:
                continue
            hist = p[(p["liga"] == liga) & (p["temporada"] < temporada) & (p["temporada"] >= temporada - n_previas)]
            equipos = sorted(set(hist["id_local"]) | set(hist["id_visita"]) | set(actual["id_local"]) | set(actual["id_visita"]))
            par = ajustar(hist, equipos, asc, desc)
            pr, lh, la = predecir(par, actual)
            salida.append(pd.DataFrame({"partido_id": actual["partido_id"].to_numpy(), "p_l": pr[:, 0], "p_e": pr[:, 1],
                                        "p_v": pr[:, 2], "lambda_l": lh, "lambda_v": la}))
    return pd.concat(salida, ignore_index=True)


def pronosticar_con_pesos(p: pd.DataFrame, temporadas: list[int], xi: float, n_previas: int = 3) -> pd.DataFrame:
    """Reestima en cada ventana con los partidos de ventanas anteriores, ponderados por exp(−ξ·días)."""
    salida = []
    for temporada in temporadas:
        for liga in sorted(p["liga"].unique()):
            actual, asc, desc = _contexto(p, liga, temporada)
            if actual.empty:
                continue
            base = p[(p["liga"] == liga) & (p["temporada"] <= temporada) & (p["temporada"] >= temporada - n_previas)]
            equipos = sorted(set(base["id_local"]) | set(base["id_visita"]))
            for v in sorted(actual["ventana"].unique()):
                hist = base[base["ventana"] < v]
                inicio = actual.loc[actual["ventana"] == v, "fecha"].min()
                dias = (inicio - hist["fecha"]).dt.days.to_numpy()
                par = ajustar(hist, equipos, asc, desc, pesos=np.exp(-xi * dias))
                obj = actual[actual["ventana"] == v]
                pr, lh, la = predecir(par, obj)
                salida.append(pd.DataFrame({"partido_id": obj["partido_id"].to_numpy(), "p_l": pr[:, 0], "p_e": pr[:, 1],
                                            "p_v": pr[:, 2], "lambda_l": lh, "lambda_v": la}))
    return pd.concat(salida, ignore_index=True)
