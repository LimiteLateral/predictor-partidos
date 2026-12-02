"""M2: Poisson dinámico score-driven (Koopman y Lit, 2019), referencia estadística.

Estados: ataque a_i y defensa d_i por equipo, y ventaja local h_l por liga.
  log λ_local  = μ_l + h_l/2 + a_i − d_j
  log λ_visita = μ_l − h_l/2 + a_j − d_i
Observación: goles a los 90 minutos, Poisson con corrección de Dixon–Coles (ρ).
Actualización tras el partido con el error de goles (la puntuación de Poisson):
  a_i += κ_a·e_local ; d_j −= κ_d·e_local ; a_j += κ_a·e_visita ; d_i −= κ_d·e_visita
  h_l += κ_h·(e_local − e_visita)
donde e = w·(goles − λ) + (1 − w)·(tiros al arco·r_l − λ), con r_l los goles por
tiro al arco de la liga (señal de reemplazo del xG). Transición entre partidos:
los estados del equipo se multiplican por φ^(Δ/7), con Δ los días sin jugar.
Un ascendido parte de (a_asc, d_asc).

Hiperparámetros (8): κ_a, κ_d, κ_h, φ, ρ, w, a_asc, d_asc. Se estiman por
máxima verosimilitud de los pronósticos un paso adelante en las últimas N
temporadas de entrenamiento (N se elige con el estudio de origen móvil), con los
estados calentados desde 2007/08.

Variantes de la literatura (se prueban en el notebook 03): escalar la puntuación
por la inversa de la información de Fisher (Creal, Koopman y Lucas, 2013) y una
ganancia mayor al inicio de cada temporada, cuando la fuerza de un equipo es más
incierta (idea de Glicko; Glickman, 1999).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

from . import config
from .goles import nll_dc, probabilidades_lev

NOMBRES = ["kappa_ataque", "kappa_defensa", "kappa_local", "phi_semanal", "rho", "w_goles", "ataque_ascendido",
           "defensa_ascendido"]


@njit(cache=True)
def _filtro(liga, il, iv, ven, dia, gl, gv, arco_l, arco_v, reset_l, reset_v, objetivo,
            mu, h0, r_arco, n_eq, ka, kd, kh, phi, rho, w, a_asc, d_asc,
            jl, jv, escala, gamma, tau):
    n = len(il)
    att = np.zeros(n_eq); dfn = np.zeros(n_eq); ult = np.full(n_eq, -1)
    hadv = h0.copy()
    lh = np.empty(n); la = np.empty(n)
    post = np.empty((n, 5))
    ll = 0.0
    i = 0
    while i < n:
        j = i
        while j < n and ven[j] == ven[i]:
            j += 1
        # pronósticos de la ventana con los estados previos
        for m in range(i, j):
            if reset_l[m]:
                att[il[m]] = a_asc; dfn[il[m]] = d_asc; ult[il[m]] = dia[m]
            if reset_v[m]:
                att[iv[m]] = a_asc; dfn[iv[m]] = d_asc; ult[iv[m]] = dia[m]
            fl = phi ** ((dia[m] - ult[il[m]]) / 7.0) if ult[il[m]] >= 0 else 1.0
            fv = phi ** ((dia[m] - ult[iv[m]]) / 7.0) if ult[iv[m]] >= 0 else 1.0
            l = liga[m]
            lh[m] = math.exp(mu[l] + 0.5 * hadv[l] + att[il[m]] * fl - dfn[iv[m]] * fv)
            la[m] = math.exp(mu[l] - 0.5 * hadv[l] + att[iv[m]] * fv - dfn[il[m]] * fl)
            if objetivo[m] > 0:
                x = gl[m]; y = gv[m]
                tau = 1.0
                if x == 0 and y == 0:
                    tau = 1 - lh[m] * la[m] * rho
                elif x == 0 and y == 1:
                    tau = 1 + lh[m] * rho
                elif x == 1 and y == 0:
                    tau = 1 + la[m] * rho
                elif x == 1 and y == 1:
                    tau = 1 - rho
                ll += objetivo[m] * (math.log(max(tau, 1e-10)) + x * math.log(lh[m]) - lh[m] - math.lgamma(x + 1)
                                     + y * math.log(la[m]) - la[m] - math.lgamma(y + 1))
        # actualización con los resultados de la ventana
        for m in range(i, j):
            for e in (il[m], iv[m]):
                if ult[e] >= 0:
                    f = phi ** ((dia[m] - ult[e]) / 7.0)
                    att[e] *= f; dfn[e] *= f
                ult[e] = dia[m]
            l = liga[m]
            sl = gl[m]; sv = gv[m]
            if arco_l[m] >= 0 and arco_v[m] >= 0:
                sl = w * gl[m] + (1 - w) * arco_l[m] * r_arco[l]
                sv = w * gv[m] + (1 - w) * arco_v[m] * r_arco[l]
            el = (sl - lh[m]) / lh[m] ** escala; ev = (sv - la[m]) / la[m] ** escala
            # impulso de inicio de temporada (idea de Glicko): más ganancia con pocos partidos jugados
            gl_ = 1.0 + gamma * math.exp(-jl[m] / tau) if gamma > 0 else 1.0
            gv_ = 1.0 + gamma * math.exp(-jv[m] / tau) if gamma > 0 else 1.0
            att[il[m]] += ka * gl_ * el; dfn[iv[m]] -= kd * gv_ * el
            att[iv[m]] += ka * gv_ * ev; dfn[il[m]] -= kd * gl_ * ev
            hadv[l] += kh * (el - ev)
            post[m, 0] = att[il[m]]; post[m, 1] = dfn[il[m]]
            post[m, 2] = att[iv[m]]; post[m, 3] = dfn[iv[m]]; post[m, 4] = hadv[l]
        i = j
    return ll, lh, la, post


def _transformar(u: np.ndarray) -> dict:
    par = {
        "kappa_ataque": math.exp(u[0]), "kappa_defensa": math.exp(u[1]), "kappa_local": math.exp(u[2]),
        "phi_semanal": 1 / (1 + math.exp(-u[3])), "rho": 0.2 * math.tanh(u[4]),
        "w_goles": 1 / (1 + math.exp(-u[5])), "ataque_ascendido": u[6], "defensa_ascendido": u[7],
    }
    if len(u) > 8:
        par["impulso_gamma"] = math.exp(u[8])
        par["impulso_tau"] = math.exp(u[9])
    return par


class PoissonDinamico:
    """``escala``: 0 = puntuación sin escalar (Koopman y Lit, 2019); 1 = escalada por la inversa de la
    información de Fisher (Creal, Koopman y Lucas, 2013). ``impulso``: ganancia mayor al inicio de
    la temporada, κ·(1 + γ·exp(−j/τ)) con j los partidos ya jugados por el equipo (idea de Glicko)."""

    def __init__(self, p: pd.DataFrame, escala: float = 0.0, impulso: bool = False, fin_constantes: int | None = None):
        """``fin_constantes``: última temporada con la que se calculan μ_l y r_l (10 temporadas hasta ella).
        Por defecto 2023/24; en el estudio de origen móvil es la temporada anterior a la pronosticada."""
        self.escala, self.impulso = float(escala), bool(impulso)
        fin_c = config.TEMP_ENTRENA_FIN if fin_constantes is None else fin_constantes
        p = p.sort_values(["ventana", "fecha", "partido_id"]).reset_index(drop=True)
        self.p = p
        self.ligas = sorted(p["liga"].unique())
        li = {l: k for k, l in enumerate(self.ligas)}
        entrena = p[(p["temporada"] >= fin_c - 9) & (p["temporada"] <= fin_c)]
        calienta = p[p["temporada"] < config.TEMP_ENTRENA_INI]
        g = entrena.groupby("liga")
        # μ_l: nivel de goles de la liga (fijo); h0: ventaja local inicial; r_l: goles por tiro al arco
        self.mu = np.array([math.log(((g.get_group(l)["goles_local"] + g.get_group(l)["goles_visita"]) / 2).mean())
                            for l in self.ligas])
        if calienta.empty:  # si los datos empiezan después de 2013/14 (prueba de sensibilidad)
            calienta = entrena
        gc = calienta.groupby("liga")
        self.h0 = np.array([math.log(gc.get_group(l)["goles_local"].mean() / gc.get_group(l)["goles_visita"].mean())
                            for l in self.ligas])
        self.r_arco = np.array([(g.get_group(l)["goles_local"].sum() + g.get_group(l)["goles_visita"].sum())
                                / (g.get_group(l)["arco_local"].sum() + g.get_group(l)["arco_visita"].sum())
                                for l in self.ligas])
        # reinicio de estados: primer partido de un ascendido en la temporada
        primero_l = ~p.duplicated(["id_local", "temporada"])  # aproximación inicial
        largo = pd.concat([
            pd.DataFrame({"pos": p.index, "eq": p["id_local"], "temp": p["temporada"], "asc": p["ascendido_local"], "lado": 0}),
            pd.DataFrame({"pos": p.index, "eq": p["id_visita"], "temp": p["temporada"], "asc": p["ascendido_visita"], "lado": 1}),
        ]).sort_values(["pos", "lado"])
        primero = ~largo.duplicated(["eq", "temp"])
        largo["reset"] = primero & largo["asc"].astype(bool)
        self.reset_l = largo[largo["lado"] == 0].set_index("pos")["reset"].reindex(p.index).to_numpy()
        self.reset_v = largo[largo["lado"] == 1].set_index("pos")["reset"].reindex(p.index).to_numpy()
        largo["j"] = largo.groupby(["eq", "temp"]).cumcount().astype(float)
        self.j_l = largo[largo["lado"] == 0].set_index("pos")["j"].reindex(p.index).to_numpy()
        self.j_v = largo[largo["lado"] == 1].set_index("pos")["j"].reindex(p.index).to_numpy()
        del primero_l
        self.arr = dict(
            liga=p["liga"].map(li).to_numpy(np.int64), il=p["id_local"].to_numpy(np.int64),
            iv=p["id_visita"].to_numpy(np.int64), ven=p["ventana"].to_numpy(np.int64),
            dia=((p["fecha"] - pd.Timestamp("2000-01-01")).dt.days).to_numpy(np.int64),
            gl=p["goles_local"].to_numpy(np.int64), gv=p["goles_visita"].to_numpy(np.int64),
            arco_l=p["arco_local"].fillna(-1).to_numpy(np.float64), arco_v=p["arco_visita"].fillna(-1).to_numpy(np.float64),
        )
        self.n_eq = int(max(p["id_local"].max(), p["id_visita"].max()) + 1)

    def _correr(self, par: dict, objetivo: np.ndarray):
        a = self.arr
        return _filtro(a["liga"], a["il"], a["iv"], a["ven"], a["dia"], a["gl"], a["gv"], a["arco_l"], a["arco_v"],
                       self.reset_l, self.reset_v, objetivo, self.mu, self.h0, self.r_arco, self.n_eq,
                       par["kappa_ataque"], par["kappa_defensa"], par["kappa_local"], par["phi_semanal"], par["rho"],
                       par["w_goles"], par["ataque_ascendido"], par["defensa_ascendido"],
                       self.j_l, self.j_v, self.escala, par.get("impulso_gamma", 0.0), par.get("impulso_tau", 1.0))

    def pesos(self, n_temporadas: int, fin: int, vida_media: float | None = None) -> np.ndarray:
        """Peso de cada partido en la verosimilitud: 1 dentro de la ventana (o 0,5^(antigüedad/vida_media))."""
        t = self.p["temporada"].to_numpy()
        desde = max(config.TEMP_MIN_ENTRENA, fin - n_temporadas + 1)
        dentro = (t >= desde) & (t <= fin)
        w = dentro.astype(float)
        if vida_media:
            w *= 0.5 ** ((fin - t) / vida_media)
        return w

    def estimar(self, u0: np.ndarray | None = None, n_temporadas: int = 5, fin: int | None = None,
                vida_media: float | None = None) -> dict:
        """Estima los hiperparámetros con la verosimilitud de las ``n_temporadas`` que terminan en ``fin``.

        Con ``vida_media`` (en temporadas), cada partido pesa 0,5^(antigüedad/vida_media) (Klinkenberg, 2004).
        """
        fin = config.TEMP_ENTRENA_FIN if fin is None else fin
        objetivo = self.pesos(n_temporadas, fin, vida_media)
        n_obj = objetivo.sum()

        def f(u):
            ll = self._correr(_transformar(u), objetivo)[0]
            return -ll / n_obj

        if u0 is None:
            u0 = np.array([math.log(0.03), math.log(0.03), math.log(0.002), 2.5, -0.3, 0.0, -0.2, -0.2])
            if self.impulso:
                u0 = np.r_[u0, math.log(0.5), math.log(5.0)]
        res = minimize(f, u0, method="L-BFGS-B", options={"maxiter": 400})
        res2 = minimize(f, res.x, method="Nelder-Mead", options={"maxiter": 1500, "xatol": 1e-4, "fatol": 1e-7})
        mejor = res2 if res2.fun < res.fun else res
        self.n_temporadas_, self.fin_, self.vida_media_ = n_temporadas, fin, vida_media
        self.nll_entrena_ = mejor.fun
        self.u_ = mejor.x
        self.par_ = _transformar(mejor.x)
        self.ll_media_ = -mejor.fun
        return self.par_

    def nll_temporada(self, temporada: int, par: dict | None = None) -> float:
        """Log-verosimilitud negativa media de los pronósticos un paso adelante de una temporada."""
        par = par or self.par_
        objetivo = (self.p["temporada"] == temporada).to_numpy().astype(float)
        return -self._correr(par, objetivo)[0] / objetivo.sum()

    def nll_partidos(self, par: dict | None = None) -> np.ndarray:
        """NLL del marcador de cada partido (en el orden de ``self.p``) con pronósticos un paso adelante."""
        par = par or self.par_
        _, lh, la, _ = self._correr(par, np.zeros(len(self.p)))
        return nll_dc(lh, la, par["rho"], self.arr["gl"], self.arr["gv"])

    def pronosticar(self, par: dict | None = None) -> pd.DataFrame:
        par = par or self.par_
        _, lh, la, post = self._correr(par, np.zeros(len(self.p)))
        pr = probabilidades_lev(lh, la, par["rho"])
        out = pd.DataFrame({"partido_id": self.p["partido_id"].to_numpy(), "p_l": pr[:, 0], "p_e": pr[:, 1],
                            "p_v": pr[:, 2], "lambda_l": lh, "lambda_v": la})
        estados = pd.DataFrame({
            "partido_id": self.p["partido_id"].to_numpy(),
            "ataque_local": post[:, 0], "defensa_local": post[:, 1],
            "ataque_visita": post[:, 2], "defensa_visita": post[:, 3], "ventaja_local_liga": post[:, 4],
        })
        return out, estados
