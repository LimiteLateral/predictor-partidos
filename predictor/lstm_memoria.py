"""M1: red LSTM con memoria por equipo (modelo principal).

Adaptación de JODIE (Kumar et al., 2019) y TGN (Rossi et al., 2020) al fútbol:
- Cada equipo tiene una memoria (h, c) de ``dim`` dimensiones.
- Antes del partido, h se proyecta según los días sin jugar:
  ĥ = h ⊙ exp(−softplus(v)·Δ/30), un decaimiento aprendido por dimensión
  (versión exponencial de la proyección de JODIE, análoga a φ^(Δ/7) en M2).
- Una cabeza recibe ĥ_local, ĥ_visita y la liga y entrega log λ_local y log λ_visita.
  L–E–V sale de la matriz de marcadores con corrección de Dixon–Coles (ρ aprendido).
- Después del partido, una celda LSTM actualiza la memoria de cada equipo con
  goles, tiros al arco (reemplazo del xG), condición de local, días de descanso,
  goles esperados por la cabeza y la memoria del rival.

Entrenamiento: orden cronológico, log-verosimilitud de los goles de las últimas
``temporadas_entrena`` temporadas hasta 2023/24 (las anteriores solo calientan la
memoria, desde 2007/08), retropropagación truncada cada ``tbptt`` ventanas y
parada temprana con 2024/25.
Los partidos de una misma ventana se pronostican con la memoria previa a la
ventana y se procesan en lote; si un equipo se repite en la ventana, la
actualización se divide en sub-lotes sin equipos repetidos.

CUDA: el dispositivo se elige solo (``torch.cuda.is_available()``); en CPU el
código es el mismo.
"""
from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass, field

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":16:8")  # determinismo de cuBLAS/cuDNN en GPU

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config
from .goles import probabilidades_lev


def elegir_dispositivo(preferido: str | None = None) -> torch.device:
    if preferido:
        return torch.device(preferido)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def fijar_semillas(semilla: int = config.SEMILLA):
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False


@dataclass
class Configuracion:
    dim: int = 32                # elegido en 2024/25 (variante D)
    oculta_cabeza: int = 32
    celda: str = "lstm"          # "lstm" o "gru" (ablación)
    usar_tiros: bool = True      # ablación sin la señal de tiros al arco
    proyeccion: bool = True      # ablación sin proyección por días
    lr: float = 3e-3
    peso_l2: float = 1e-5
    tbptt: int = 26              # ventanas por paso de optimización (elegido en 2024/25)
    sesgo_olvido: float = 1.5    # sesgo inicial de la compuerta de olvido (elegido en 2024/25)
    temporadas_entrena: int = 5   # amplitud hacia atrás de la pérdida: 3 o 5 (se elige con 2024/25)
    epocas_max: int = 30
    paciencia: int = 4
    semilla: int = config.SEMILLA
    extra: dict = field(default_factory=dict)


class MemoriaEquipos(nn.Module):
    N_ENTRADAS = 9  # sin la memoria del rival

    def __init__(self, n_ligas: int, mu: np.ndarray, cfg: Configuracion):
        super().__init__()
        self.cfg = cfg
        d = cfg.dim
        self.emb_liga = nn.Embedding(n_ligas, 4)
        self.cabeza = nn.Sequential(nn.Linear(2 * d + 4, cfg.oculta_cabeza), nn.ReLU(),
                                    nn.Linear(cfg.oculta_cabeza, 2))
        self.ventaja = nn.Parameter(torch.full((n_ligas,), 0.3))
        self.register_buffer("mu", torch.tensor(mu, dtype=torch.float32))
        entrada = self.N_ENTRADAS + d
        self.celda = nn.LSTMCell(entrada, d) if cfg.celda == "lstm" else nn.GRUCell(entrada, d)
        if cfg.celda == "lstm" and cfg.sesgo_olvido:
            with torch.no_grad():  # orden de compuertas en PyTorch: entrada, olvido, celda, salida
                self.celda.bias_ih[d:2 * d].fill_(cfg.sesgo_olvido)
        self.decaimiento = nn.Parameter(torch.full((d,), -3.0))
        self.h_asc = nn.Parameter(torch.zeros(d))
        self.c_asc = nn.Parameter(torch.zeros(d))
        self.rho_raw = nn.Parameter(torch.tensor(-0.3))

    def rho(self):
        return 0.2 * torch.tanh(self.rho_raw)

    def proyectar(self, h, delta):
        if not self.cfg.proyeccion:
            return h
        return h * torch.exp(-F.softplus(self.decaimiento)[None, :] * (delta[:, None] / 30.0))

    def lambdas(self, hl, hv, liga):
        z = self.cabeza(torch.cat([hl, hv, self.emb_liga(liga)], dim=1))
        base = self.mu[liga]
        log_l = base + 0.5 * self.ventaja[liga] + z[:, 0]
        log_v = base - 0.5 * self.ventaja[liga] + z[:, 1]
        return log_l.clamp(-3, 2.5), log_v.clamp(-3, 2.5)

    def nll(self, log_l, log_v, x, y):
        lh, la = log_l.exp(), log_v.exp()
        rho = self.rho()
        tau = torch.ones_like(lh)
        tau = torch.where((x == 0) & (y == 0), 1 - lh * la * rho, tau)
        tau = torch.where((x == 0) & (y == 1), 1 + lh * rho, tau)
        tau = torch.where((x == 1) & (y == 0), 1 + la * rho, tau)
        tau = torch.where((x == 1) & (y == 1), 1 - rho, tau)
        ll = torch.log(tau.clamp_min(1e-6)) + x * log_l - lh - torch.lgamma(x + 1) + y * log_v - la - torch.lgamma(y + 1)
        return -ll


class Datos:
    """Tensores por ventana, preparados una vez y movidos al dispositivo."""

    def __init__(self, p: pd.DataFrame, dispositivo: torch.device):
        p = p.sort_values(["ventana", "fecha", "partido_id"]).reset_index(drop=True)
        self.p = p
        self.ligas = sorted(p["liga"].unique())
        li = {l: k for k, l in enumerate(self.ligas)}
        entrena = p[(p["temporada"] >= config.TEMP_ENTRENA_INI) & (p["temporada"] <= config.TEMP_ENTRENA_FIN)]
        g = entrena.groupby("liga")
        self.mu = np.array([math.log(((g.get_group(l)["goles_local"] + g.get_group(l)["goles_visita"]) / 2).mean())
                            for l in self.ligas])
        self.n_eq = int(max(p["id_local"].max(), p["id_visita"].max()) + 1)
        dia = ((p["fecha"] - pd.Timestamp("2000-01-01")).dt.days).to_numpy()
        largo = pd.concat([
            pd.DataFrame({"pos": p.index, "eq": p["id_local"], "temp": p["temporada"], "asc": p["ascendido_local"], "lado": 0}),
            pd.DataFrame({"pos": p.index, "eq": p["id_visita"], "temp": p["temporada"], "asc": p["ascendido_visita"], "lado": 1}),
        ]).sort_values(["pos", "lado"])
        largo["reset"] = (~largo.duplicated(["eq", "temp"])) & largo["asc"].astype(bool)
        reset_l = largo[largo["lado"] == 0].set_index("pos")["reset"].reindex(p.index).to_numpy()
        reset_v = largo[largo["lado"] == 1].set_index("pos")["reset"].reindex(p.index).to_numpy()

        def t(a, dtype=torch.float32):
            return torch.tensor(np.asarray(a), dtype=dtype, device=dispositivo)

        arco_l = p["arco_local"].to_numpy(float); arco_v = p["arco_visita"].to_numpy(float)
        falta = np.isnan(arco_l) | np.isnan(arco_v)
        self.todo = dict(
            liga=t(p["liga"].map(li), torch.long), il=t(p["id_local"], torch.long), iv=t(p["id_visita"], torch.long),
            dia=t(dia), gl=t(p["goles_local"]), gv=t(p["goles_visita"]),
            al=t(np.nan_to_num(arco_l)), av=t(np.nan_to_num(arco_v)), falta=t(falta.astype(float)),
            reset_l=t(reset_l, torch.bool), reset_v=t(reset_v, torch.bool),
        )
        self.temporada = p["temporada"].to_numpy()
        ven = p["ventana"].to_numpy()
        cortes = np.flatnonzero(np.diff(ven)) + 1
        self.ventanas = []  # (inicio, fin, temporada, sub-lotes)
        il = p["id_local"].to_numpy(); iv = p["id_visita"].to_numpy()
        for a, b in zip(np.r_[0, cortes], np.r_[cortes, len(p)]):
            sub, usados = [], []
            for m in range(a, b):
                for k, s in enumerate(usados):
                    if il[m] not in s and iv[m] not in s:
                        s.update((il[m], iv[m])); sub[k].append(m); break
                else:
                    usados.append({il[m], iv[m]}); sub.append([m])
            self.ventanas.append((a, b, int(self.temporada[a]),
                                  [torch.tensor(s, device=dispositivo) for s in sub]))


class Entrenador:
    def __init__(self, p: pd.DataFrame, cfg: Configuracion | None = None, dispositivo: str | None = None):
        self.cfg = cfg or Configuracion()
        fijar_semillas(self.cfg.semilla)
        self.dev = elegir_dispositivo(dispositivo)
        self.datos = Datos(p, self.dev)
        self.modelo = MemoriaEquipos(len(self.datos.ligas), self.datos.mu, self.cfg).to(self.dev)

    # ---------------------------------------------------------------- recorrido cronológico
    def _recorrer(self, temp_hasta: int, entrenar_desde: int | None = None, opt=None, guardar=False):
        """Recorre las ventanas hasta ``temp_hasta`` inclusive.

        Si ``opt`` no es None, entrena con las ventanas de temporadas >= ``entrenar_desde``.
        Devuelve la NLL media por temporada y, si ``guardar``, los λ pronosticados.
        """
        d, m, cfg = self.datos.todo, self.modelo, self.cfg
        dim = cfg.dim
        H = torch.zeros(self.datos.n_eq, dim, device=self.dev)
        C = torch.zeros(self.datos.n_eq, dim, device=self.dev)
        ult = torch.full((self.datos.n_eq,), -1.0, device=self.dev)
        nll_por_temp: dict[int, list] = {}
        guard_l, guard_v = [], []
        perdida_acum, pasos = 0.0, 0
        for k, (a, b, temp, subs) in enumerate(self.datos.ventanas):
            if temp > temp_hasta:
                break
            entrena = opt is not None and temp >= entrenar_desde
            ctx = torch.enable_grad() if entrena else torch.no_grad()
            with ctx:
                sl = slice(a, b)
                il, iv, liga, dia = d["il"][sl], d["iv"][sl], d["liga"][sl], d["dia"][sl]
                # reinicio de ascendidos (primer partido de la temporada)
                rl, rv = d["reset_l"][sl], d["reset_v"][sl]
                if rl.any() or rv.any():
                    idx = torch.cat([il[rl], iv[rv]])
                    H = H.index_copy(0, idx, m.h_asc.expand(len(idx), dim))
                    C = C.index_copy(0, idx, m.c_asc.expand(len(idx), dim))
                    ult = ult.index_copy(0, idx, torch.cat([dia[rl], dia[rv]]))
                dl = torch.where(ult[il] >= 0, dia - ult[il], torch.zeros_like(dia))
                dv = torch.where(ult[iv] >= 0, dia - ult[iv], torch.zeros_like(dia))
                hl, hv = m.proyectar(H[il], dl), m.proyectar(H[iv], dv)
                log_l, log_v = m.lambdas(hl, hv, liga)
                nll = m.nll(log_l, log_v, d["gl"][sl], d["gv"][sl])
                nll_por_temp.setdefault(temp, []).append(nll.detach().sum().item())
                nll_por_temp.setdefault(-temp, []).append(b - a)
                if guardar:
                    guard_l.append(log_l.detach().exp().cpu()); guard_v.append(log_v.detach().exp().cpu())
                if entrena:
                    perdida_acum = perdida_acum + nll.sum()
                    pasos += b - a
                # actualización de memoria por sub-lotes sin equipos repetidos
                for s in subs:
                    s_loc = s - a
                    e_l, e_v = il[s_loc], iv[s_loc]
                    dl_s = torch.where(ult[e_l] >= 0, dia[s_loc] - ult[e_l], torch.zeros_like(dia[s_loc]))
                    dv_s = torch.where(ult[e_v] >= 0, dia[s_loc] - ult[e_v], torch.zeros_like(dia[s_loc]))
                    h_l, h_v = m.proyectar(H[e_l], dl_s), m.proyectar(H[e_v], dv_s)
                    usar = 1.0 if cfg.usar_tiros else 0.0
                    gl, gv = d["gl"][s], d["gv"][s]
                    al, av, falta = d["al"][s] * usar, d["av"][s] * usar, d["falta"][s] * usar
                    lam_l, lam_v = log_l[s_loc].detach(), log_v[s_loc].detach()
                    uno = torch.ones_like(gl)
                    x_l = torch.stack([gl / 3, gv / 3, al / 10, av / 10, falta, uno, dl_s.clamp(max=60) / 30, lam_l, lam_v], 1)
                    x_v = torch.stack([gv / 3, gl / 3, av / 10, al / 10, falta, 0 * uno, dv_s.clamp(max=60) / 30, lam_v, lam_l], 1)
                    x = torch.cat([torch.cat([x_l, h_v.detach()], 1), torch.cat([x_v, h_l.detach()], 1)], 0)
                    e = torch.cat([e_l, e_v])
                    h_prev = torch.cat([h_l, h_v], 0)
                    if cfg.celda == "lstm":
                        h_new, c_new = m.celda(x, (h_prev, C[e]))
                        C = C.index_copy(0, e, c_new)
                    else:
                        h_new = m.celda(x, h_prev)
                    H = H.index_copy(0, e, h_new)
                    ult = ult.index_copy(0, e, torch.cat([dia[s_loc], dia[s_loc]]))
            if entrena and ((k + 1) % cfg.tbptt == 0):
                opt.zero_grad()
                (perdida_acum / max(pasos, 1)).backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                opt.step()
                perdida_acum, pasos = 0.0, 0
                H, C = H.detach(), C.detach()
        if opt is not None and pasos:
            opt.zero_grad()
            (perdida_acum / pasos).backward()
            opt.step()
        medias = {t: sum(v) / sum(nll_por_temp[-t]) for t, v in nll_por_temp.items() if t > 0}
        salida = {"nll": medias, "H": H.detach(), "C": C.detach(), "ult": ult.detach()}
        if guardar:
            salida["lambda_l"] = torch.cat(guard_l).numpy()
            salida["lambda_v"] = torch.cat(guard_v).numpy()
        return salida

    def entrenar(self, verbose: bool = True) -> dict:
        cfg = self.cfg
        opt = torch.optim.Adam(self.modelo.parameters(), lr=cfg.lr, weight_decay=cfg.peso_l2)
        mejor, mejor_estado, sin_mejora, historia = math.inf, None, 0, []
        desde = max(config.TEMP_ENTRENA_INI, config.TEMP_ENTRENA_FIN - cfg.temporadas_entrena + 1)
        for ep in range(cfg.epocas_max):
            t0 = time.time()
            self.modelo.train()
            r = self._recorrer(config.TEMP_ENTRENA_FIN, desde, opt)
            self.modelo.eval()
            v = self._recorrer(config.TEMP_VALIDA)["nll"][config.TEMP_VALIDA]
            tr = np.mean([r["nll"][t] for t in range(desde, config.TEMP_ENTRENA_FIN + 1)])
            historia.append({"epoca": ep + 1, "nll_entrena": tr, "nll_valida": v, "segundos": time.time() - t0})
            if verbose:
                print(f"época {ep + 1:2d}  NLL entrena {tr:.4f}  valida 2024/25 {v:.4f}  ({time.time() - t0:.0f} s)", flush=True)
            if v < mejor - 1e-5:
                mejor, mejor_estado, sin_mejora = v, copy.deepcopy(self.modelo.state_dict()), 0
            else:
                sin_mejora += 1
                if sin_mejora >= cfg.paciencia:
                    break
        self.modelo.load_state_dict(mejor_estado)
        self.historia = pd.DataFrame(historia)
        return {"nll_valida": mejor, "epocas": len(historia)}

    def pronosticar(self, temp_hasta: int = config.TEMP_VIVO) -> tuple[pd.DataFrame, dict]:
        self.modelo.eval()
        r = self._recorrer(temp_hasta, guardar=True)
        n = len(r["lambda_l"])
        p = self.datos.p.iloc[:n]
        rho = float(self.modelo.rho().detach())
        pr = probabilidades_lev(r["lambda_l"], r["lambda_v"], rho)
        out = pd.DataFrame({"partido_id": p["partido_id"].to_numpy(), "p_l": pr[:, 0], "p_e": pr[:, 1], "p_v": pr[:, 2],
                            "lambda_l": r["lambda_l"], "lambda_v": r["lambda_v"]})
        return out, {"H": r["H"].cpu(), "C": r["C"].cpu(), "ult": r["ult"].cpu()}
