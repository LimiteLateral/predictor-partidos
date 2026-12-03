"""App Streamlit: Próxima fecha, Ficha del equipo, Desempeño y Backtest.

Uso: streamlit run app/app.py
Lee la base data/predictor.duckdb que dejan los notebooks 01 a 06.
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from predictor import config, db, decision  # noqa: E402

st.set_page_config(page_title="Predictor de partidos de fútbol", layout="wide")

MODELOS = {"M1_lstm": "M1 LSTM", "M2_poisson_dinamico": "M2 Poisson dinámico", "M3_random_forest": "M3 Random Forest",
           "fusion_tardia": "Fusión M1+M2+M3", "mercado_b365_shin": "Mercado (Bet365 Shin)"}


@st.cache_data
def cargar():
    p = db.partidos()
    cu = db.leer("select * from cuotas")
    pron = db.pronosticos(list(MODELOS))
    conf = db.leer("select * from configuracion_decision").iloc[0].to_dict()
    return p, cu, pron, conf


@st.cache_data
def cargar_tabla(nombre):
    return db.leer(f"select * from {nombre}")


p, cu, pron, conf = cargar()
ELEGIDO, UMBRAL, APOSTAR = conf["modelo"], float(conf["umbral"]), bool(conf["apostar"])

st.sidebar.title("Predictor de partidos")
pagina = st.sidebar.radio("Página", ["Próxima fecha", "Ficha del equipo", "Desempeño", "Backtest"])
banca = st.sidebar.number_input("Banca disponible (CLP)", min_value=0, value=100_000, step=10_000)
st.sidebar.caption(f"Modelo de decisión: {MODELOS.get(ELEGIDO, ELEGIDO)} · umbral de ventaja {UMBRAL:.0%} · "
                   "un cuarto de Kelly con tope de 2% de la banca.")
if not APOSTAR:
    if conf.get("regla") == "R1":
        st.sidebar.warning("La regla de apuesta exige que el modelo pronostique mejor que el mercado y que la ganancia de "
                           "validación no se explique por haber elegido el mejor umbral (Reality Check). En 2024/25 no se "
                           "cumple: la recomendación vigente es no apostar. La tabla muestra las ventajas solo como información.")
    else:
        st.sidebar.warning("La validación 2024/25 no mostró valor frente al mercado: la recomendación vigente es no apostar. "
                           "La tabla muestra las ventajas solo como información.")
st.sidebar.caption("Herramienta de apoyo analítico. No intermedia apuestas. Juego responsable; solo mayores de edad.")


def probs(modelo):
    return pron[pron.modelo == modelo].set_index("partido_id")[["p_l", "p_e", "p_v"]]


# ------------------------------------------------------------------------------------------- Próxima fecha
if pagina == "Próxima fecha":
    st.header("Próxima fecha")
    con_pron = p[p.partido_id.isin(probs(ELEGIDO).index) & (p.temporada >= config.TEMP_PRUEBA)]
    ventanas = con_pron.groupby("ventana")["ventana_inicio"].first().sort_index(ascending=False)
    etiqueta = {v: f"{pd.Timestamp(f).date()} ({'vie–lun' if pd.Timestamp(f).weekday() == 4 else 'mar–jue'})"
                for v, f in ventanas.items()}
    ven = st.selectbox("Ventana de decisión", list(ventanas.index), format_func=etiqueta.get)
    st.caption("Demostración con la última ventana disponible en la base (2026/27). En operación, el ETL agrega "
               "el calendario de la próxima fecha y las cuotas pre-cierre del viernes o martes.")
    q = con_pron[con_pron.ventana == ven].merge(cu, on="partido_id")
    pm = probs(ELEGIDO).loc[q.partido_id].to_numpy()
    mk = probs("mercado_b365_shin").reindex(q.partido_id).to_numpy()
    otros = np.stack([probs(m).reindex(q.partido_id).to_numpy() for m in ["M1_lstm", "M2_poisson_dinamico", "M3_random_forest"]])
    rango = np.nanmax(otros, axis=0) - np.nanmin(otros, axis=0)
    ap = decision.elegir_apuestas(pm, q[["b365_l", "b365_e", "b365_v"]].to_numpy(), UMBRAL)
    if not APOSTAR:
        ap["apuesta"] = False
    f = (0.25 * (ap["p"] * ap["cuota"] - 1) / (ap["cuota"] - 1)).clip(0, 0.02)
    tabla = pd.DataFrame({
        "Fecha": q.fecha.dt.date, "Liga": q.liga.map(config.LIGAS), "Local": q.local, "Visita": q.visita,
        "Modelo L/E/V": [f"{a:.0%} / {b:.0%} / {c:.0%}" for a, b, c in pm],
        "Mercado L/E/V": ["—" if np.isnan(r).any() else f"{r[0]:.0%} / {r[1]:.0%} / {r[2]:.0%}" for r in mk],
        "Desacuerdo entre modelos (pp)": (rango.max(axis=1) * 100).round(1),
        "Cuotas Bet365": [f"{a:.2f} / {b:.2f} / {c:.2f}" for a, b, c in q[["b365_l", "b365_e", "b365_v"]].to_numpy()],
        "Mejor ventaja": ap["ventaja"].map(lambda v: f"{v:+.1%}"),
        "Sugerencia": np.where(ap["apuesta"], decision.RESULTADOS[ap["resultado_apostado"]], "No apostar"),
        "Monto (CLP)": np.where(ap["apuesta"], (f * banca).round(-2), 0).astype(int),
    })
    st.dataframe(tabla, hide_index=True, width="stretch")
    st.caption("La sugerencia por defecto es no apostar. Solo se apuesta si la ventaja p × cuota − 1 supera el "
               "umbral elegido en 2024/25. El desacuerdo entre M1, M2 y M3 indica la incertidumbre del pronóstico.")

# ------------------------------------------------------------------------------------------- Ficha del equipo
elif pagina == "Ficha del equipo":
    st.header("Ficha del equipo")
    est = cargar_tabla("estados")
    eq = cargar_tabla("equipos")
    recientes = eq[eq.ultima_temporada >= config.TEMP_PRUEBA].sort_values("equipo")
    nombre = st.selectbox("Equipo", recientes.equipo, index=int(np.flatnonzero(recientes.equipo.to_numpy() == "Liverpool")[0])
                          if "Liverpool" in set(recientes.equipo) else 0)
    eid = int(eq.loc[eq.equipo == nombre, "equipo_id"].iloc[0])
    largo = pd.concat([
        est[est.id_local == eid][["fecha", "ataque_local", "defensa_local"]].set_axis(["fecha", "Ataque", "Defensa"], axis=1),
        est[est.id_visita == eid][["fecha", "ataque_visita", "defensa_visita"]].set_axis(["fecha", "Ataque", "Defensa"], axis=1),
    ]).sort_values("fecha")
    largo = largo[largo.fecha >= "2014-07-01"]
    fig = px.line(largo.melt("fecha", var_name="Estado", value_name="valor"), x="fecha", y="valor", color="Estado",
                  title=f"{nombre}: ataque y defensa del Poisson dinámico (log de goles respecto del promedio de la liga)")
    st.plotly_chart(fig, width="stretch")
    ultimos = p[(p.id_local == eid) | (p.id_visita == eid)].sort_values("fecha").tail(10)
    pm = probs(ELEGIDO).reindex(ultimos.partido_id)
    st.subheader("Últimos 10 partidos")
    st.dataframe(pd.DataFrame({
        "Fecha": ultimos.fecha.dt.date.to_numpy(), "Local": ultimos.local.to_numpy(), "Visita": ultimos.visita.to_numpy(),
        "Marcador": (ultimos.goles_local.astype(str) + "–" + ultimos.goles_visita.astype(str)).to_numpy(),
        "Modelo L/E/V": ["—" if np.isnan(r).any() else f"{r[0]:.0%} / {r[1]:.0%} / {r[2]:.0%}" for r in pm.to_numpy()],
    }), hide_index=True, width="stretch")

# ------------------------------------------------------------------------------------------- Desempeño
elif pagina == "Desempeño":
    st.header("Desempeño frente al mercado")
    met = cargar_tabla("metricas")
    ancha = met.pivot(index="modelo", columns="temporada", values="rps").sort_values(config.TEMP_VALIDA)
    ancha.columns = [f"RPS {c}/{str(c + 1)[2:]}" for c in ancha.columns]
    st.dataframe(ancha.style.format("{:.5f}"), width="stretch")
    st.caption("RPS: menor es mejor. 2024/25 es la validación (ahí se eligió el modelo); 2025/26 es la prueba única.")
    mon = cargar_tabla("monitoreo")
    fig = go.Figure()
    fig.add_scatter(x=mon.fecha, y=mon.modelo, name=MODELOS.get(ELEGIDO, ELEGIDO))
    fig.add_scatter(x=mon.fecha, y=mon.mercado, name="Mercado (Bet365 Shin)")
    fig.update_layout(title="RPS móvil de 300 partidos, 2025/26", yaxis_title="RPS")
    st.plotly_chart(fig, width="stretch")
    n_alertas = int(mon.alerta.sum())
    st.info(f"Monitoreo: {n_alertas} partidos con la brecha frente al mercado sobre el umbral de alerta." if n_alertas
            else "Monitoreo: sin alertas en 2025/26.")

# ------------------------------------------------------------------------------------------- Backtest
else:
    st.header("Backtest 2025/26 (prueba única)")
    ap = cargar_tabla("apuestas")
    curva = cargar_tabla("curva_banca")
    hechas = ap[ap.apuesta]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Apuestas", f"{len(hechas)}")
    c2.metric("ROI (apuesta fija)", f"{hechas.ganancia.mean():+.1%}" if len(hechas) else "—")
    c3.metric("Acierto", f"{hechas.gana.mean():.1%}" if len(hechas) else "—")
    c4.metric("Banca final (Kelly)", f"{curva.banca.iloc[-1]:.1f}" if len(curva) else "100")
    if len(curva):
        st.plotly_chart(px.line(curva, x="fecha", y="banca", title="Banca con un cuarto de Kelly (inicio = 100)"),
                        width="stretch")
    por_liga = hechas.groupby("liga").agg(apuestas=("ganancia", "size"), roi=("ganancia", "mean")).reset_index()
    por_liga["liga"] = por_liga.liga.map(config.LIGAS)
    st.dataframe(por_liga, hide_index=True)
    st.caption("El ROI de una temporada es ruidoso: detectar un ROI real de 5% a cuota 3,0 requiere unas 6.400 "
               "apuestas. Por eso la prueba principal es el RPS y, con cuotas de cierre, el CLV.")
