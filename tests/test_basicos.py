"""Pruebas rápidas: métricas, Shin, reglas de calendario y ausencia de fuga de información."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from predictor import config, decision, etl, mercado, metricas  # noqa: E402


def test_rps_valores_conocidos():
    p = np.array([[1, 0, 0], [0.5, 0.3, 0.2]])
    assert metricas.rps(p, np.array([2, 0])) == pytest.approx([0.0, 0.445])


def test_shin_suma_uno_y_corrige_sesgo():
    cuotas = np.array([[1.2, 7.0, 13.0], [2.05, 3.4, 3.6]])
    ps, pp = mercado.shin(cuotas), mercado.proporcional(cuotas)
    assert ps.sum(axis=1) == pytest.approx([1, 1])
    assert ps[0, 0] > pp[0, 0] and ps[0, 2] < pp[0, 2]  # el favorito sube, el improbable baja


def test_temporada_con_corte_covid():
    assert etl.temporada(pd.Timestamp("2020-07-26")) == 2019  # fin de la Premier 2019/20
    assert etl.temporada(pd.Timestamp("2020-08-21")) == 2020  # inicio de la Ligue 1 2020/21
    assert etl.temporada(pd.Timestamp("2024-06-30")) == 2023


def test_ventana_de_decision():
    assert etl.ventana_de_decision(pd.Timestamp("2025-03-17")) == pd.Timestamp("2025-03-14")  # lunes -> viernes
    assert etl.ventana_de_decision(pd.Timestamp("2025-03-20")) == pd.Timestamp("2025-03-18")  # jueves -> martes
    assert etl.ventana_de_decision(pd.Timestamp("2025-03-15")) == pd.Timestamp("2025-03-14")  # sábado -> viernes


def test_kelly_respeta_tope():
    a = decision.elegir_apuestas(np.array([[0.9, 0.05, 0.05]]), np.array([[3.0, 3.0, 3.0]]), 0.05)
    a = decision.liquidar(a, np.array([2]))
    a["ventana"], a["partido_id"], a["fecha"] = 1, 1, pd.Timestamp("2025-01-01")
    curva = decision.curva_kelly(a)
    assert curva["banca"].iloc[0] == pytest.approx(100 + 0.02 * 100 * 2)  # tope de 2% aunque Kelly pida más


@pytest.mark.skipif(not config.DB_PATH.exists(), reason="requiere correr el notebook 01")
def test_base_sin_llaves_repetidas_y_completa():
    from predictor import db
    p = db.partidos()
    assert not p.duplicated(["liga", "temporada", "local", "visita"]).any()
    eva = p[p.temporada.between(config.TEMP_ENTRENA_INI, config.TEMP_PRUEBA)]
    conteo = eva.groupby(["liga", "temporada"]).size()
    assert (conteo.drop(("F1", 2019)) >= 306).all()


@pytest.mark.skipif(not config.DB_PATH.exists(), reason="requiere correr el notebook 05")
def test_variables_sin_fuga():
    """La forma corta de un partido se calcula solo con partidos de ventanas anteriores."""
    from predictor import db
    p = db.partidos()
    X = db.leer("select partido_id, ventana, ppg5_l from variables where temporada = 2024")
    rng = np.random.default_rng(0)
    for pid in rng.choice(X.partido_id, 25, replace=False):
        m = p[p.partido_id == pid].iloc[0]
        eq = m.id_local
        prev = p[((p.id_local == eq) | (p.id_visita == eq)) & (p.ventana < m.ventana)].sort_values(["fecha", "partido_id"]).tail(5)
        pts = [3 if (r.goles_local > r.goles_visita) == (r.id_local == eq) and r.goles_local != r.goles_visita
               else (1 if r.goles_local == r.goles_visita else 0) for r in prev.itertuples()]
        esperado = X.loc[X.partido_id == pid, "ppg5_l"].iloc[0]
        if not np.isnan(esperado):
            assert np.mean(pts) == pytest.approx(esperado)
