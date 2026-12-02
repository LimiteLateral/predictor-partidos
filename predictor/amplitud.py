"""Estudio de amplitud hacia atrás y de mejoras de la literatura, con origen móvil (v1.1).

Pregunta: ¿conviene estimar cada modelo con más temporadas hacia atrás? Más datos bajan la
varianza de la estimación, pero las temporadas antiguas pueden describir un fútbol distinto
(deriva de concepto; Gama et al., 2014). Klinkenberg (2004) propone elegir la ventana, o el
peso de cada ejemplo, minimizando el error de generalización estimado. Eso se hace aquí.

Diseño (Tashman, 2000):
- Orígenes: se pronostican 2022/23, 2023/24 y 2024/25, cada una solo con datos anteriores.
  La prueba 2025/26 no participa.
- Candidatas: 3, 5, 7 y 10 temporadas, y 10 temporadas ponderadas con peso 0,5^(antigüedad/3).
- M2 y M3 se estiman con la ventana que termina en o − 1 y se evalúan en o. M1 entrena con la
  ventana que termina en o − 2, elige la época con o − 1 y se evalúa en o: así la temporada
  evaluada no participa en la parada temprana, que es una forma de selección (Cawley y Talbot, 2010).
- M1 se repite con 3 semillas: la variación entre semillas es ruido que la regla debe superar.
- Las constantes de liga (μ_l, r_l) se calculan solo con temporadas anteriores al origen.

Regla, declarada antes de ver los resultados. Una alternativa reemplaza a la base (la
configuración de la v1.0) solo si cumple todo lo siguiente:
1. Menor pérdida media en los tres orígenes juntos.
2. Menor pérdida en al menos 2 de los 3 orígenes.
3. Mejora distinguible del ruido de los partidos: Diebold–Mariano unilateral con p < 0,10.
4. En M1, además, la mejora supera dos errores estándar del ruido entre semillas.
Si varias cumplen, gana la de menor pérdida media. Si ninguna cumple, se queda la base.
Pérdida: NLL del marcador en M1 y M2 (su función objetivo); log-loss L–E–V en M3.
Las mejoras de la literatura se prueban después, con la misma regla, sobre la ventana elegida.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Callable

import numpy as np
import pandas as pd

from . import config, db, metricas
from .goles import nll_dc, nll_mezcla, probabilidades_lev

VENTANAS = {"3": {"n": 3}, "5": {"n": 5}, "7": {"n": 7}, "10": {"n": 10},
            "10p": {"n": 10, "vida_media": config.VIDA_MEDIA_TEMPORADAS}}
ETIQUETAS = {"3": "3 temporadas", "5": "5 temporadas", "7": "7 temporadas", "10": "10 temporadas",
             "10p": "10 ponderadas (vida media 3)", "5a": "5 antiguas (o−10 a o−6)"}


_MEJORAS = {"Fisher": "puntuación escalada por Fisher", "impulso": "ganancia de inicio de temporada",
            "ordinal": "ordinal (Frank y Hall)", "pi": "pi-ratings"}


def etiqueta(c: str) -> str:
    """Nombre legible de una configuración: '10', '10p', '5+Fisher', '10+ordinal+pi', '5 ensamble'."""
    if c.endswith(" ensamble"):
        return f"{etiqueta(c[:-9])}, ensamble de semillas"
    base, *extras = c.split("+")
    return " + ".join([ETIQUETAS.get(base, base)] + [_MEJORAS.get(e, e) for e in extras])


def _temp(o: int) -> str:
    return f"{o}/{str(o + 1)[2:]}"


def _metricas_lev(pr: np.ndarray, y: np.ndarray) -> dict:
    return {"log_loss": metricas.log_loss(pr, y), "rps": metricas.rps(pr, y)}


# ------------------------------------------------------------------------------------- caché
def con_cache(nombre: str, firma: dict, calcular: Callable[[], tuple[pd.DataFrame, pd.DataFrame]],
              recalcular: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Guarda el estudio en DuckDB (tablas estudio_<nombre>_resumen y _partidos) con la firma de su
    configuración. Si la firma coincide y ``recalcular`` es False, lo lee en vez de recalcularlo."""
    firma_txt = json.dumps(firma, sort_keys=True, default=str)
    clave = hashlib.sha256(firma_txt.encode()).hexdigest()[:16]
    t_res, t_par = f"estudio_{nombre}_resumen", f"estudio_{nombre}_partidos"
    if not recalcular:
        try:
            res = db.leer(f"select * from {t_res}")
            if (res["firma"] == clave).all():
                print(f"Estudio {nombre}: se usa el resultado guardado (firma {clave}).")
                return res.drop(columns="firma"), db.leer(f"select * from {t_par}")
        except Exception:
            pass
    res, par = calcular()
    db.escribir(t_res, res.assign(firma=clave))
    db.escribir(t_par, par)
    return res, par


# ------------------------------------------------------------------------------------- regla
def regla(partidos: pd.DataFrame, base: str, candidatos: list[str], perdida: str,
          alfa: float = config.ALFA_REGLA, semillas: pd.DataFrame | None = None) -> tuple[pd.DataFrame, str]:
    """Aplica la regla de decisión. Devuelve la tabla y la configuración elegida.

    ``partidos``: una fila por (config, origen, partido[, semilla]) con la columna ``perdida``.
    Con varias semillas, la pérdida de cada partido se promedia entre semillas (pérdida esperada
    de un modelo). ``semillas``: pérdida media por (config, semilla), para el ruido entre semillas.
    """
    piv = partidos.pivot_table(index=["origen", "partido_id"], columns="config", values=perdida, aggfunc="mean")
    piv = piv[[base] + candidatos].dropna()
    por_origen = piv.groupby(level="origen").mean()
    filas = []
    for c in [base] + candidatos:
        fila = {"config": c, "descripcion": etiqueta(c)}
        fila.update({_temp(o): por_origen.loc[o, c] for o in por_origen.index})
        fila["media"] = piv[c].mean()
        if c != base:
            d = piv[c] - piv[base]
            dm = metricas.diebold_mariano(piv[c].to_numpy(), piv[base].to_numpy())
            gana = int((por_origen[c] < por_origen[base]).sum())
            ok = bool(d.mean() < 0 and gana >= 2 and dm["p_unilateral"] < alfa)
            fila.update({"dif_vs_base": d.mean(), "origenes_mejor": f"{gana} de {len(por_origen)}",
                         "p_dm": dm["p_unilateral"]})
            if semillas is not None:
                sb = semillas[semillas.config == base]["perdida"]
                sc = semillas[semillas.config == c]["perdida"]
                ee = float(np.sqrt(sb.var(ddof=1) / len(sb) + sc.var(ddof=1) / len(sc)))
                fila["ee_semillas"] = ee
                ok = ok and d.mean() < -2 * ee
            fila["cumple"] = ok
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    ganadoras = tabla[tabla.get("cumple", pd.Series(False, index=tabla.index)).fillna(False).astype(bool)]
    elegida = ganadoras.sort_values("media")["config"].iloc[0] if len(ganadoras) else base
    return tabla, elegida


# ------------------------------------------------------------------------------------- M2
def estudio_m2(p: pd.DataFrame, variantes: dict, origenes=config.ORIGENES, verbose=True):
    """Poisson dinámico. ``variantes``: nombre -> dict(n, vida_media, desplazamiento, escala, impulso)."""
    from .poisson_dinamico import PoissonDinamico

    resumen, partidos = [], []
    for o in origenes:
        modelos = {}
        for nombre, v in variantes.items():
            t0 = time.time()
            clave = (v.get("escala", 0.0), v.get("impulso", False))
            if clave not in modelos:
                modelos[clave] = PoissonDinamico(p, escala=clave[0], impulso=clave[1], fin_constantes=o - 1)
            m = modelos[clave]
            fin = o - 1 - v.get("desplazamiento", 0)
            par = m.estimar(n_temporadas=v["n"], fin=fin, vida_media=v.get("vida_media"))
            pron, _ = m.pronosticar(par)
            nll = nll_dc(pron["lambda_l"], pron["lambda_v"], par["rho"], m.p["goles_local"], m.p["goles_visita"])
            t = m.p["temporada"].to_numpy()
            desde = max(config.TEMP_MIN_ENTRENA, fin - v["n"] + 1)
            ent, val = (t >= desde) & (t <= fin), t == o
            y = m.p["y"].to_numpy()
            pr = pron[["p_l", "p_e", "p_v"]].to_numpy()
            met = _metricas_lev(pr[val], y[val])
            ids = m.p["partido_id"].to_numpy()
            ll_ent = metricas.log_loss(pr[ent], y[ent])
            resumen.append({"config": nombre, "origen": o, "desde": desde, "hasta": fin, "n_entrena": int(ent.sum()),
                            "perdida_entrena": nll[ent].mean(), "perdida_valida": nll[val].mean(),
                            "log_loss_entrena": ll_ent.mean(), "log_loss_valida": met["log_loss"].mean(),
                            "exceso_entrena": _exceso(ll_ent, ids[ent]), "exceso_valida": _exceso(met["log_loss"], ids[val]),
                            "rps_valida": met["rps"].mean(),
                            "segundos": time.time() - t0, **{k: par[k] for k in ("kappa_ataque", "phi_semanal", "w_goles")}})
            partidos.append(pd.DataFrame({"config": nombre, "origen": o, "partido_id": m.p["partido_id"].to_numpy()[val],
                                          "nll": nll[val], **met, "p_l": pr[val, 0], "p_e": pr[val, 1], "p_v": pr[val, 2]}))
            if verbose:
                r = resumen[-1]
                print(f"M2 {nombre:>10} {_temp(o)}  entrena {r['perdida_entrena']:.4f}  valida {r['perdida_valida']:.4f}"
                      f"  ({r['segundos']:.0f} s)", flush=True)
    return pd.DataFrame(resumen), pd.concat(partidos, ignore_index=True)


# ------------------------------------------------------------------------------------- M1
def estudio_m1(p: pd.DataFrame, variantes: dict, origenes=config.ORIGENES, semillas=(2026, 2027, 2028),
               dispositivo: str | None = None, verbose=True):
    """LSTM con memoria. Entrena hasta o − 2, para con o − 1 y se evalúa en o, con varias semillas."""
    from .lstm_memoria import Configuracion, Datos, Entrenador, elegir_dispositivo

    dev = elegir_dispositivo(dispositivo)
    resumen, partidos = [], []
    for o in origenes:
        datos = Datos(p, dev, fin_constantes=o - 2)
        q = datos.p
        t = q["temporada"].to_numpy()
        for nombre, v in variantes.items():
            for s in semillas:
                t0 = time.time()
                cfg = Configuracion(temporadas_entrena=v["n"], vida_media=v.get("vida_media"), semilla=s)
                ent = Entrenador(p, cfg, datos=datos)
                r = ent.entrenar(verbose=False, temp_fin=o - 2, temp_valida=o - 1)
                pron, _ = ent.pronosticar(temp_hasta=o)
                n = len(pron)
                nll = nll_dc(pron["lambda_l"], pron["lambda_v"], ent.rho_, q["goles_local"].iloc[:n], q["goles_visita"].iloc[:n])
                tt = t[:n]
                m_ent, m_par, m_val = (tt >= ent.desde_) & (tt <= o - 2), tt == o - 1, tt == o
                y = q["y"].to_numpy()[:n]
                pr = pron[["p_l", "p_e", "p_v"]].to_numpy()
                met = _metricas_lev(pr[m_val], y[m_val])
                ids = pron["partido_id"].to_numpy()
                ll_ent = metricas.log_loss(pr[m_ent], y[m_ent])
                resumen.append({"config": nombre, "origen": o, "semilla": s, "desde": ent.desde_, "hasta": o - 2,
                                "n_entrena": int(m_ent.sum()), "perdida_entrena": nll[m_ent].mean(),
                                "perdida_parada": nll[m_par].mean(), "perdida_valida": nll[m_val].mean(),
                                "log_loss_entrena": ll_ent.mean(), "log_loss_valida": met["log_loss"].mean(),
                                "exceso_entrena": _exceso(ll_ent, ids[m_ent]), "exceso_valida": _exceso(met["log_loss"], ids[m_val]),
                                "rps_valida": met["rps"].mean(), "epocas": r["epocas"], "segundos": time.time() - t0})
                partidos.append(pd.DataFrame({
                    "config": nombre, "origen": o, "semilla": s, "partido_id": pron["partido_id"].to_numpy()[m_val],
                    "nll": nll[m_val], **met, "p_l": pr[m_val, 0], "p_e": pr[m_val, 1], "p_v": pr[m_val, 2],
                    "lambda_l": pron["lambda_l"].to_numpy()[m_val], "lambda_v": pron["lambda_v"].to_numpy()[m_val],
                    "rho": ent.rho_}))
                if verbose:
                    x = resumen[-1]
                    print(f"M1 {nombre:>4} {_temp(o)} semilla {s}  entrena {x['perdida_entrena']:.4f}  parada "
                          f"{x['perdida_parada']:.4f}  valida {x['perdida_valida']:.4f}  ({x['epocas']} épocas, "
                          f"{x['segundos']:.0f} s)", flush=True)
    return pd.DataFrame(resumen), pd.concat(partidos, ignore_index=True)


def ensamble_m1(partidos: pd.DataFrame, config_: str) -> pd.DataFrame:
    """Pérdidas por partido del ensamble de semillas de una configuración (mezcla de marcadores)."""
    q = partidos[partidos.config == config_]
    filas = []
    for o, g in q.groupby("origen"):
        piv = {c: g.pivot(index="partido_id", columns="semilla", values=c) for c in ["nll", "p_l", "p_e", "p_v"]}
        nll = nll_mezcla(piv["nll"].to_numpy().T)
        pr = np.column_stack([piv[c].mean(axis=1).to_numpy() for c in ["p_l", "p_e", "p_v"]])
        y = _y(piv["nll"].index)
        filas.append(pd.DataFrame({"config": f"{config_} ensamble", "origen": o, "partido_id": piv["nll"].index,
                                   "nll": nll, **_metricas_lev(pr, y), "p_l": pr[:, 0], "p_e": pr[:, 1], "p_v": pr[:, 2]}))
    return pd.concat(filas, ignore_index=True)


_Y, _MERCADO = {}, {}


def _y(ids) -> np.ndarray:
    if not _Y:
        p = db.partidos()
        _Y.update(dict(zip(p["partido_id"], p["y"])))
    return np.array([_Y[i] for i in ids])


def ll_mercado(ids) -> np.ndarray:
    """Log-loss L–E–V del mercado (Bet365 sin margen, método de Shin) por partido; NaN si no hay cuota."""
    if not _MERCADO:
        m = db.leer("select partido_id, p_l, p_e, p_v from pronosticos where modelo = 'mercado_b365_shin'")
        ll = metricas.log_loss(m[["p_l", "p_e", "p_v"]].to_numpy(), _y(m["partido_id"]))
        _MERCADO.update(dict(zip(m["partido_id"], ll)))
    return np.array([_MERCADO.get(i, np.nan) for i in ids])


def _exceso(ll_modelo: np.ndarray, ids) -> float:
    """Log-loss del modelo menos el del mercado en los mismos partidos: descuenta lo difícil de cada temporada."""
    d = np.asarray(ll_modelo) - ll_mercado(ids)
    return float(np.nanmean(d))


# ------------------------------------------------------------------------------------- M3
def estudio_rf(X: pd.DataFrame, mejor: dict, variantes: dict, origenes=config.ORIGENES, verbose=True):
    """Random Forest. ``variantes``: nombre -> dict(n, vida_media, desplazamiento, ordinal, pi)."""
    from . import random_forest as rf, variables

    resumen, partidos = [], []
    for o in origenes:
        va = X[X["temporada"] == o]
        for nombre, v in variantes.items():
            t0 = time.time()
            fin = o - 1 - v.get("desplazamiento", 0)
            desde = max(config.TEMP_MIN_ENTRENA, fin - v["n"] + 1)
            tr = X[(X["temporada"] >= desde) & (X["temporada"] <= fin)]
            cols = variables.columnas(int(mejor["n_corto"]), pi=v.get("pi", False))
            m = rf.ajustar(tr, cols, mejor, fin, v.get("ordinal", False), v.get("vida_media"))
            pr_tr, pr_va = rf.proba_lev(m, tr[cols]), rf.proba_lev(m, va[cols])
            met_tr, met = _metricas_lev(pr_tr, tr["y"].to_numpy()), _metricas_lev(pr_va, va["y"].to_numpy())
            resumen.append({"config": nombre, "origen": o, "desde": desde, "hasta": fin, "n_entrena": len(tr),
                            "perdida_entrena": met_tr["log_loss"].mean(), "perdida_valida": met["log_loss"].mean(),
                            "log_loss_entrena": met_tr["log_loss"].mean(), "log_loss_valida": met["log_loss"].mean(),
                            "exceso_entrena": _exceso(met_tr["log_loss"], tr["partido_id"].to_numpy()),
                            "exceso_valida": _exceso(met["log_loss"], va["partido_id"].to_numpy()),
                            "rps_valida": met["rps"].mean(), "segundos": time.time() - t0})
            partidos.append(pd.DataFrame({"config": nombre, "origen": o, "partido_id": va["partido_id"].to_numpy(),
                                          **met, "p_l": pr_va[:, 0], "p_e": pr_va[:, 1], "p_v": pr_va[:, 2]}))
            if verbose:
                r = resumen[-1]
                print(f"M3 {nombre:>12} {_temp(o)}  entrena {r['perdida_entrena']:.4f}  valida {r['perdida_valida']:.4f}"
                      f"  ({r['segundos']:.0f} s)", flush=True)
    return pd.DataFrame(resumen), pd.concat(partidos, ignore_index=True)


# ------------------------------------------------------------------------------------- resúmenes
def brecha(resumen: pd.DataFrame) -> pd.DataFrame:
    """Brecha de generalización por configuración, cruda y ajustada por la dificultad de cada temporada.

    Cruda: log-loss L–E–V de validación − de entrenamiento. Mezcla sobreajuste con que unas temporadas
    son más fáciles de pronosticar que otras. Ajustada: lo mismo con el exceso sobre el mercado
    (log-loss del modelo − del mercado en los mismos partidos), que descuenta esa dificultad.
    """
    g = resumen.groupby("config", sort=False)
    t = pd.DataFrame({"partidos_entrena": g["n_entrena"].mean().round(), "log_loss_entrena": g["log_loss_entrena"].mean(),
                      "log_loss_valida": g["log_loss_valida"].mean(), "exceso_entrena": g["exceso_entrena"].mean(),
                      "exceso_valida": g["exceso_valida"].mean()})
    t["brecha_cruda"] = t["log_loss_valida"] - t["log_loss_entrena"]
    t["brecha_ajustada"] = t["exceso_valida"] - t["exceso_entrena"]
    return t


def ruido_semillas(partidos: pd.DataFrame, perdida: str = "nll") -> pd.DataFrame:
    """Pérdida media por (config, semilla) sobre todos los partidos de los orígenes."""
    return partidos.groupby(["config", "semilla"])[perdida].mean().rename("perdida").reset_index()


def firma(modelo: str, variantes: dict, origenes=config.ORIGENES, **extra) -> dict:
    """Identifica un estudio para la caché; ``version`` cambia si cambia el código del estudio."""
    return {"modelo": modelo, "variantes": variantes, "origenes": list(origenes), "version": "v1.1", **extra}
