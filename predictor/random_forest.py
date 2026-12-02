"""M3: Random Forest con extracción de características (enfoque paralelo).

- Pipeline de scikit-learn: imputación por mediana con indicador de faltante
  (clase 7) y bosque de clasificación (clase 5); todo se ajusta dentro de cada
  pliegue, así que la imputación no filtra información.
- Búsqueda aleatoria de hiperparámetros con validación por temporadas: se
  entrena con las 5 temporadas previas y se evalúa en la siguiente, con log-loss.
  Luego se elige entre 3 y 5 temporadas de entrenamiento.
  No se usa el error OOB: los árboles que pronostican un partido se entrenarían
  con partidos posteriores a él.
- Sin rebalanceo de clases: cambiaría las probabilidades que usa la capa de decisión.
- Calibración con una temporada que el bosque no vio, con el bosque congelado
  (FrozenEstimator); el método (sigmoide o isotónico) se elige por log-loss.
- Importancia por permutación agrupada (clase 6): cada grupo se permuta junto.
- Variantes de la literatura (estudio del notebook 05): descomposición ordinal de
  Frank y Hall (2001), ponderación por recencia (Klinkenberg, 2004) y pi-ratings
  (Constantinou y Fenton, 2013).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline

from . import config, variables

ESPACIO = {
    "max_features": ["sqrt", 0.2, 0.33, 0.5],
    "min_samples_leaf": [25, 50, 100, 200, 300, 500],
    "n_corto": [5, 9],
}


def pipeline(max_features="sqrt", min_samples_leaf=50, n_estimators=500, semilla=config.SEMILLA) -> Pipeline:
    return Pipeline([
        ("imputar", SimpleImputer(strategy="median", add_indicator=True)),
        ("bosque", RandomForestClassifier(n_estimators=n_estimators, max_features=max_features,
                                          min_samples_leaf=min_samples_leaf, n_jobs=-1, random_state=semilla)),
    ])


class BosqueOrdinal(ClassifierMixin, BaseEstimator):
    """Descomposición ordinal de Frank y Hall (2001) con dos bosques binarios.

    El resultado es ordinal (visita < empate < local). Un bosque estima P(y > visita) y otro
    P(y > empate) = P(local); P(empate) es la diferencia. Así cada bosque resuelve un problema
    binario más balanceado y se aprovecha el orden que el bosque multiclase ignora.
    """

    def __init__(self, max_features="sqrt", min_samples_leaf=50, n_estimators=500, semilla=config.SEMILLA):
        self.max_features, self.min_samples_leaf = max_features, min_samples_leaf
        self.n_estimators, self.semilla = n_estimators, semilla

    def fit(self, X, y, sample_weight=None):
        y = np.asarray(y)
        self.classes_ = np.array([0, 1, 2])
        args = (self.max_features, self.min_samples_leaf, self.n_estimators, self.semilla)
        self.mayor0_ = pipeline(*args).fit(X, (y > 0).astype(int), bosque__sample_weight=sample_weight)
        self.mayor1_ = pipeline(*args).fit(X, (y > 1).astype(int), bosque__sample_weight=sample_weight)
        return self

    def predict_proba(self, X):
        p0 = self.mayor0_.predict_proba(X)[:, 1]
        p1 = np.minimum(self.mayor1_.predict_proba(X)[:, 1], p0)  # monotonía: P(local) ≤ P(no visita)
        pr = np.clip(np.column_stack([1 - p0, p0 - p1, p1]), 1e-6, None)  # columnas: visita, empate, local
        return pr / pr.sum(axis=1, keepdims=True)


def pesos_recencia(temporadas: np.ndarray, fin: int, vida_media: float | None) -> np.ndarray | None:
    """0,5^(antigüedad/vida_media) por fila (Klinkenberg, 2004); None si no se pondera."""
    if not vida_media:
        return None
    return 0.5 ** ((fin - np.asarray(temporadas)) / vida_media)


def ajustar(tr: pd.DataFrame, cols: list[str], mejor: dict, fin: int, ordinal: bool = False,
            vida_media: float | None = None, n_estimators: int = 500, semilla=config.SEMILLA):
    """Bosque (multiclase u ordinal) con pesos por recencia opcionales."""
    mf, msl = _parse_mf(mejor["max_features"]), int(mejor["min_samples_leaf"])
    w = pesos_recencia(tr["temporada"].to_numpy(), fin, vida_media)
    if ordinal:
        return BosqueOrdinal(mf, msl, n_estimators, semilla).fit(tr[cols], tr["y"], sample_weight=w)
    return pipeline(mf, msl, n_estimators, semilla).fit(tr[cols], tr["y"], bosque__sample_weight=w)


def _orden(proba: np.ndarray, clases: np.ndarray) -> np.ndarray:
    """De las columnas de scikit-learn (clases 0, 1, 2) al orden (local, empate, visita)."""
    pos = {c: k for k, c in enumerate(clases)}
    return proba[:, [pos[2], pos[1], pos[0]]]


def proba_lev(modelo, X: pd.DataFrame) -> np.ndarray:
    return _orden(modelo.predict_proba(X), modelo.classes_)


def busqueda(X: pd.DataFrame, n_iter: int = 14, temporadas_valida=(2020, 2021, 2022), semilla=config.SEMILLA,
             n_estimators: int = 300, n_temporadas: int = config.MAX_TEMPORADAS) -> pd.DataFrame:
    rng = np.random.default_rng(semilla)
    combinaciones = [(mf, msl, n) for mf in ESPACIO["max_features"] for msl in ESPACIO["min_samples_leaf"]
                     for n in ESPACIO["n_corto"]]
    elegidas = [combinaciones[i] for i in rng.choice(len(combinaciones), size=n_iter, replace=False)]
    filas = []
    for mf, msl, n in elegidas:
        cols = variables.columnas(n)
        perdidas = []
        t0 = time.time()
        for tv in temporadas_valida:
            tr = X[(X["temporada"] >= _desde(tv - 1, n_temporadas)) & (X["temporada"] < tv)]
            va = X[X["temporada"] == tv]
            m = pipeline(mf, msl, n_estimators).fit(tr[cols], tr["y"])
            perdidas.append(log_loss(va["y"], m.predict_proba(va[cols]), labels=m.classes_))
        filas.append({"max_features": str(mf), "min_samples_leaf": msl, "n_corto": n,
                      "log_loss": float(np.mean(perdidas)), "segundos": time.time() - t0})
        print(filas[-1], flush=True)
    return pd.DataFrame(filas).sort_values("log_loss").reset_index(drop=True)


def _parse_mf(v):
    try:
        return float(v)
    except ValueError:
        return v


def _desde(temp_hasta: int, n_temporadas: int | None) -> int:
    """Primera temporada de entrenamiento: las últimas n_temporadas hasta temp_hasta (None = desde 2014/15)."""
    if n_temporadas is None:
        return config.TEMP_ENTRENA_INI
    return max(config.TEMP_MIN_ENTRENA, temp_hasta - n_temporadas + 1)


def entrenar_calibrado(X: pd.DataFrame, mejor: dict, temp_hasta: int, temp_calibra: int, metodo: str,
                       n_temporadas: int | None = None, **variante):
    """Bosque entrenado con las últimas n_temporadas hasta temp_hasta y calibrado en temp_calibra (que no vio)."""
    bosque, cols = entrenar_sin_calibrar(X, mejor, temp_hasta, n_temporadas, **variante)
    ca = X[X["temporada"] == temp_calibra]
    cal = CalibratedClassifierCV(FrozenEstimator(bosque), method=metodo).fit(ca[cols], ca["y"])
    return bosque, cal, cols


def elegir_calibracion(X: pd.DataFrame, mejor: dict, n_temporadas: int | None = None, **variante) -> pd.DataFrame:
    """Elige entre calibrar (sigmoide o isotónico) y no calibrar, con un esquema anterior a la validación.

    - Calibrar: el bosque se entrena hasta 2021/22 y se calibra en 2022/23.
    - No calibrar: el bosque usa 2022/23 para entrenar (hasta 2022/23).
    En ambos casos se mide el log-loss en 2023/24, así que la comparación incluye el
    costo de reservar una temporada para calibrar.
    """
    ev = X[X["temporada"] == 2023]
    filas = []
    for metodo in ("sigmoid", "isotonic"):
        bosque, cal, cols = entrenar_calibrado(X, mejor, 2021, 2022, metodo, n_temporadas, **variante)
        filas.append({"metodo": metodo, "log_loss_2023_24": log_loss(ev["y"], cal.predict_proba(ev[cols]), labels=cal.classes_)})
    bosque, cols = entrenar_sin_calibrar(X, mejor, 2022, n_temporadas, **variante)
    filas.append({"metodo": "ninguna", "log_loss_2023_24": log_loss(ev["y"], bosque.predict_proba(ev[cols]), labels=bosque.classes_)})
    return pd.DataFrame(filas).sort_values("log_loss_2023_24").reset_index(drop=True)


def entrenar_sin_calibrar(X: pd.DataFrame, mejor: dict, temp_hasta: int, n_temporadas: int | None = None,
                          ordinal: bool = False, vida_media: float | None = None, pi: bool = False):
    cols = variables.columnas(int(mejor["n_corto"]), pi=pi)
    tr = X[(X["temporada"] >= _desde(temp_hasta, n_temporadas)) & (X["temporada"] <= temp_hasta)]
    return ajustar(tr, cols, mejor, temp_hasta, ordinal, vida_media), cols


def entrenar_final(X: pd.DataFrame, mejor: dict, objetivo: int, metodo: str, n_temporadas: int | None = None,
                   **variante):
    """Modelo para pronosticar la temporada ``objetivo`` sin usar datos de ella.

    Sin calibración: entrena hasta objetivo − 1. Con calibración: entrena hasta
    objetivo − 2 y calibra en objetivo − 1. Devuelve (modelo, columnas, detalle).
    """
    if metodo == "ninguna":
        bosque, cols = entrenar_sin_calibrar(X, mejor, objetivo - 1, n_temporadas, **variante)
        d = _desde(objetivo - 1, n_temporadas)
        return bosque, cols, f"entrena {d}/{str(d + 1)[2:]}–{objetivo - 1}/{str(objetivo)[2:]}"
    bosque, cal, cols = entrenar_calibrado(X, mejor, objetivo - 2, objetivo - 1, metodo, n_temporadas, **variante)
    d = _desde(objetivo - 2, n_temporadas)
    return cal, cols, f"entrena {d}/{str(d + 1)[2:]}–{objetivo - 2}/{str(objetivo - 1)[2:]}, calibra {objetivo - 1}/{str(objetivo)[2:]}"


def importancia_agrupada(modelo, X: pd.DataFrame, cols: list[str], grupos: dict, repeticiones: int = 5,
                         semilla=config.SEMILLA) -> pd.DataFrame:
    """Aumento del log-loss al permutar cada grupo con un mismo orden de filas (clase 6)."""
    rng = np.random.default_rng(semilla)
    base = log_loss(X["y"], modelo.predict_proba(X[cols]), labels=modelo.classes_)
    filas = []
    for nombre, miembros in grupos.items():
        miembros = [c for c in miembros if c in cols]
        aumentos = []
        for _ in range(repeticiones):
            Xp = X[cols].copy()
            orden = rng.permutation(len(Xp))
            Xp[miembros] = Xp[miembros].to_numpy()[orden]
            aumentos.append(log_loss(X["y"], modelo.predict_proba(Xp), labels=modelo.classes_) - base)
        filas.append({"grupo": nombre, "variables": ", ".join(miembros), "aumento_log_loss": float(np.mean(aumentos)),
                      "desv": float(np.std(aumentos))})
    return pd.DataFrame(filas).sort_values("aumento_log_loss", ascending=False).reset_index(drop=True)
