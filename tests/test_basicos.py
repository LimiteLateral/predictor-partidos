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


def test_nll_dc_es_una_distribucion():
    """La corrección de Dixon–Coles conserva la normalización: la NLL es una regla de puntaje propia."""
    from predictor import goles
    x, y = np.meshgrid(np.arange(15), np.arange(15))
    nll = goles.nll_dc(np.full(x.size, 1.6), np.full(x.size, 1.1), -0.08, x.ravel(), y.ravel())
    assert np.exp(-nll).sum() == pytest.approx(1.0, abs=1e-6)


def test_ensamble_no_empeora_la_nll_media():
    """Desigualdad de Jensen: la NLL de la mezcla nunca supera la NLL media de los miembros."""
    from predictor import goles
    nlls = np.random.default_rng(1).uniform(1, 5, size=(3, 200))
    assert (goles.nll_mezcla(nlls) <= nlls.mean(axis=0) + 1e-12).all()


def test_pi_ratings_suma_cero_y_ascendidos():
    """Sin ascendidos, lo que gana un equipo lo pierde el otro (con la transferencia γ entre condiciones)."""
    from predictor import pi_ratings
    p = pd.DataFrame({"partido_id": [0, 1, 2], "liga": "E0", "temporada": 2020, "ventana": [0, 1, 2],
                      "fecha": pd.to_datetime(["2020-09-01", "2020-09-08", "2020-09-15"]),
                      "id_local": [0, 1, 0], "id_visita": [1, 0, 1], "goles_local": [3, 0, 1], "goles_visita": [0, 0, 1]})
    pi = pi_ratings.pi_historico(p)
    assert pi.loc[0, "pi_dif"] == 0  # primer partido: equipos promedio
    assert pi.loc[1, "pi_fuera_v"] > 0 and pi.loc[1, "pi_casa_l"] < 0  # el 3-0 sube al 0 y baja al 1
    assert pi_ratings.esperado(0.0) == 0 and pi_ratings.esperado(3.0) == pytest.approx(9.0)


def test_bosque_ordinal_entrega_probabilidades():
    from predictor import random_forest as rf
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300)})
    y = np.digitize(X["a"] + rng.normal(scale=0.5, size=300), [-0.5, 0.5])
    m = rf.BosqueOrdinal(min_samples_leaf=10, n_estimators=50).fit(X, y)
    pr = m.predict_proba(X)
    assert pr.shape == (300, 3) and np.allclose(pr.sum(axis=1), 1) and (pr > 0).all()
    assert np.corrcoef(X["a"], pr[:, 2])[0, 1] > 0.5  # más 'a' -> más probable la clase alta


def test_regla_conserva_la_base_si_no_hay_mejora_clara():
    from predictor import amplitud
    rng = np.random.default_rng(0)
    filas = []
    for o in (2022, 2023, 2024):
        base = rng.normal(1.0, 0.3, 500)
        filas += [pd.DataFrame({"config": "5", "origen": o, "partido_id": range(500), "x": base}),
                  pd.DataFrame({"config": "10", "origen": o, "partido_id": range(500),
                                "x": base + 0.05 * (-1) ** np.arange(500) + (0.001 if o == 2022 else -0.0005)}),
                  pd.DataFrame({"config": "3", "origen": o, "partido_id": range(500), "x": base - 0.02})]
    t, elegida = amplitud.regla(pd.concat(filas), "5", ["10", "3"], "x")
    assert elegida == "3"  # mejora en los 3 orígenes y no es ruido
    t, elegida = amplitud.regla(pd.concat(filas), "5", ["10"], "x")
    assert elegida == "5"  # gana en 2 de 3 orígenes por milésimas, pero es ruido: se queda la base


def test_reality_check_distingue_ganancia_real_de_azar():
    from predictor import regla_apuesta
    rng = np.random.default_rng(3)
    bloques = np.repeat(np.arange(300), 6)
    azar = rng.normal(-0.05, 1, size=(1800, 8))  # ninguna regla gana en esperanza
    assert regla_apuesta.reality_check(azar, bloques, B=500) > 0.5
    real = azar.copy()
    real[:, 3] += 0.2  # una regla con ganancia esperada clara
    assert regla_apuesta.reality_check(real, bloques, B=500) < 0.05


def test_condicion_de_kelly_es_la_diferencia_de_log_loss():
    """Con cuotas justas, el crecimiento de Kelly es log-loss del mercado − log-loss del modelo."""
    from predictor import regla_apuesta
    rng = np.random.default_rng(4)
    q = rng.dirichlet([4, 3, 3], size=2000)
    y = np.array([rng.choice([2, 1, 0], p=fila) for fila in q])  # columnas: local, empate, visita
    tabla = pd.DataFrame({"y": y, "m_l": q[:, 0], "m_e": q[:, 1], "m_v": q[:, 2]})
    igual = regla_apuesta.superioridad(tabla.assign(p_l=q[:, 0], p_e=q[:, 1], p_v=q[:, 2]))
    assert igual["crecimiento_teorico"] == pytest.approx(0.0, abs=1e-12)
    ruido = rng.dirichlet([1, 1, 1], size=2000) * 0.3 + q * 0.7  # modelo peor: mezcla la verdad con ruido
    peor = regla_apuesta.superioridad(tabla.assign(p_l=ruido[:, 0], p_e=ruido[:, 1], p_v=ruido[:, 2]))
    assert peor["crecimiento_teorico"] < 0 and peor["p_superioridad"] > 0.9
    # el crecimiento de apostar en proporción con cuotas justas coincide con la diferencia de log-loss
    yy = np.where(y == 2, 0, np.where(y == 1, 1, 2))
    crecimiento = np.mean(np.log(ruido[np.arange(2000), yy] / q[np.arange(2000), yy]))
    assert crecimiento == pytest.approx(peor["crecimiento_teorico"], rel=1e-9)


def test_tablero_deja_valores_validos_para_json():
    from predictor import tablero
    assert tablero._limpiar(float("nan")) is None
    assert tablero._limpiar(np.bool_(True)) is True
    assert isinstance(tablero._limpiar(np.int64(3)), int)
    assert tablero._limpiar(0.123456789, 3) == 0.123


def test_tablero_lee_cada_archivo_exportado():
    from predictor import tablero
    for nombre in tablero.TABLAS:
        filas, meta = tablero.leer(nombre)
        assert len(filas) > 0, nombre
        assert any(m.get("type") == "code" for m in meta), nombre
    partidos, _ = tablero.leer("partidos")  # archivo en columnas: debe quedar una fila por partido
    assert {"partido_id", "p_l", "p_e", "p_v"} <= set(partidos.columns)
    assert partidos.partido_id.is_unique


@pytest.mark.parametrize("pagina", ["Tablero de BI", "Ficha del equipo", "Desempeño", "Backtest"])
def test_app_muestra_cada_pagina_sin_errores(pagina):
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file(str(config.RAIZ / "app" / "app.py"), default_timeout=120)
    app.run()
    app.sidebar.radio[0].set_value(pagina).run()
    assert not app.exception, [e.value for e in app.exception]


def test_riesgo_es_la_perdida_pesimista_en_deciles():
    from predictor import proximos
    assert proximos.riesgo(np.array([0.95, 0.90, 0.50, 0.30, 0.05])).tolist() == [1, 1, 5, 7, 10]


def test_plataforma_lee_csv_de_football_data():
    from predictor import proximos
    texto = ("﻿Div,Date,Time,HomeTeam,AwayTeam,Referee,B365H,B365D,B365A\n"
             "E0,05/12/2026,15:00,Arsenal,Chelsea,,2.10,3.40,3.60\n"
             "E2,05/12/2026,15:00,Barnsley,Wigan,,2.00,3.30,3.80\n")
    d = proximos.normalizar(proximos.leer_csv(texto.encode("utf-8")))
    assert len(d) == 1 and d.loc[0, "liga"] == "E0"
    assert d.loc[0, "fecha"] == pd.Timestamp("2026-12-05") and d.loc[0, "hora"] == "15:00:00"
    assert d.loc[0, "temporada"] == 2026 and d.loc[0, "b365_v"] == 3.60 and np.isnan(d.loc[0, "goles_local"])


def test_plataforma_agrega_resultados_y_calendario():
    from predictor import db, proximos
    p, cu = db.partidos(), db.leer("select * from cuotas")
    v = int(p["ventana"].max()) - 1
    base = p[p["ventana"] < v - 1]
    cols = ["liga", "temporada", "fecha", "hora", "local", "visita", "goles_local", "goles_visita", "goles_local_ht",
            "goles_visita_ht", "tiros_local", "tiros_visita", "arco_local", "arco_visita", "rojas_local", "rojas_visita"]
    res = p[p["ventana"] == v - 1].merge(cu, on="partido_id")[cols + ["b365_l", "b365_e", "b365_v", "max_l", "max_e", "max_v"]]
    cal = p[p["ventana"] == v].merge(cu, on="partido_id")[cols + ["b365_l", "b365_e", "b365_v", "max_l", "max_e", "max_v"]]
    cal = cal.assign(goles_local=np.nan, goles_visita=np.nan)
    ext, cu2, futuros, _ = proximos.extender(base, cu, res, cal, cal["fecha"].min())
    assert len(ext) == len(base) + len(res) + len(cal) and len(futuros) == len(cal)
    assert ext.loc[ext["partido_id"].isin(futuros), "ventana"].nunique() == 1
    assert ext.loc[ext["partido_id"].isin(futuros), "ventana"].iloc[0] == ext["ventana"].max()
    assert ext["partido_id"].is_unique and set(futuros) <= set(cu2["partido_id"])
    # los resultados que la base ya tiene no se agregan dos veces
    ext2, _, _, _ = proximos.extender(ext[~ext["partido_id"].isin(futuros)], cu2, res, cal.iloc[:0], cal["fecha"].min())
    assert len(ext2) == len(base) + len(res)
