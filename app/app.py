"""App Streamlit: Próximos partidos, Tablero de BI, Ficha del equipo, Desempeño y Backtest.

Uso: streamlit run app/app.py
Lee la base data/predictor.duckdb que dejan los notebooks 01 a 09. La página Próximos partidos descarga
el calendario y los resultados nuevos de football-data.co.uk y pronostica sin reentrenar (predictor/proximos.py).
La página Tablero de BI lee los archivos que exporta el notebook 08 (app/tablero_bi.py).
"""
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from predictor import config, db, proximos  # noqa: E402
import tablero_bi  # noqa: E402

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
pagina = st.sidebar.radio("Página", ["Próximos partidos", "Tablero de BI", "Ficha del equipo", "Desempeño", "Backtest"])
banca = st.sidebar.number_input("Banca disponible (CLP)", min_value=0, value=100_000, step=10_000)
st.sidebar.caption(f"Modelo de decisión: {MODELOS.get(ELEGIDO, ELEGIDO)} · umbral de ventaja {UMBRAL:.0%} · "
                   "un cuarto de Kelly con tope de 2% de la banca.")
if not APOSTAR:
    if conf.get("regla") == "R1":
        st.sidebar.warning("La regla de apuesta exige que el modelo pronostique mejor que el mercado y que la ganancia de "
                           "validación no se explique por haber elegido el mejor umbral (Reality Check). En 2024/25 no se "
                           "cumple: la recomendación vigente es no apostar. En Próximos partidos se puede activar o no.")
    else:
        st.sidebar.warning("La validación 2024/25 no mostró valor frente al mercado: la recomendación vigente es no apostar. "
                           "La tabla muestra las ventajas solo como información.")
st.sidebar.caption("Herramienta de apoyo analítico. No intermedia apuestas. Juego responsable; solo mayores de edad.")


def probs(modelo):
    return pron[pron.modelo == modelo].set_index("partido_id")[["p_l", "p_e", "p_v"]]


# ------------------------------------------------------------------------------------------- Próximos partidos
if pagina == "Próximos partidos":
    st.header("Próximos partidos")
    st.caption(f"Partidos por jugar de las 5 ligas: cuotas de Bet365, probabilidades del mejor modelo "
               f"({MODELOS.get(ELEGIDO, ELEGIDO)}, elegido en la validación 2024/25), riesgo de la apuesta candidata "
               "y recomendación.")

    def ejecutar(fn, **kw):
        with st.status("Actualizando…", expanded=False) as estado:
            try:
                t, inf = fn(avance=lambda texto: estado.update(label=texto), **kw)
            except Exception as e:  # noqa: BLE001 — se muestra al usuario
                estado.update(label="No se pudo actualizar", state="error")
                st.error(f"{type(e).__name__}: {e}")
                return
            estado.update(label=f"Listo: {inf.por_jugar} partidos por jugar", state="complete")
        st.session_state["proximos"] = (t, inf.como_dict())

    b1, b2, b3 = st.columns(3)
    if b1.button("Actualizar desde internet", type="primary", width="stretch",
                 help="Descarga de football-data.co.uk los resultados de la temporada y el calendario con cuotas, "
                      "actualiza los modelos sin reentrenar y pronostica. Toma alrededor de un minuto."):
        ejecutar(proximos.actualizar)
    if b3.button("Demostración sin internet", width="stretch",
                 help="Usa la última fecha completa de la base (28 al 31 de agosto de 2026) como si fuera futura y "
                      "muestra además el resultado real."):
        ejecutar(proximos.simular, guardar=True)
    with b2.expander("Subir CSV de football-data"):
        subidos = st.file_uploader("fixtures.csv y, si se quiere, los CSV de la temporada (E0, SP1, I1, D1, F1)",
                                   type="csv", accept_multiple_files=True)
        if subidos and st.button("Usar estos archivos"):
            ejecutar(proximos.actualizar, archivos=subidos)

    if "proximos" not in st.session_state:
        st.session_state["proximos"] = proximos.cargar_guardado()
    t, inf = st.session_state["proximos"]
    if inf:
        nuevos = ("" if str(inf.get("fuente", "")).startswith("demostración")
                  else f" · {inf.get('resultados_nuevos', 0)} resultados nuevos incorporados a los modelos")
        st.caption(f"Datos: {inf.get('fuente', '')} · actualizado {inf.get('actualizado', '')}{nuevos}.")
        for aviso in inf.get("avisos") or []:
            st.warning(aviso)
    if t is None or not len(t):
        st.info("Todavía no hay partidos por jugar cargados. football-data.co.uk publica las cuotas del fin de "
                "semana los viernes en la tarde y las de mitad de semana los martes en la tarde (hora del Reino "
                "Unido); entre medio, el calendario puede no traer partidos futuros. Mientras tanto, la "
                "demostración muestra cómo se ve una fecha completa.")
        st.stop()

    demo = "resultado_real" in t.columns and t["resultado_real"].notna().any()
    aplicar_r1 = st.toggle("Aplicar la regla validada R1", value=False,
                           help="R1 solo deja apostar si el modelo pronostica mejor que el mercado y si la ganancia de "
                                "validación pasa el Reality Check (notebook 06, sección 5). En 2024/25 no se cumple.")
    if aplicar_r1:
        st.info("Regla R1 activa: ningún modelo pronostica mejor que el mercado, así que no se recomienda ninguna "
                "apuesta. Las ventajas y el riesgo quedan como información.")
    else:
        st.warning("Modo supuesto: se recomienda apostar cuando la ventaja de M1 supera el umbral elegido en la "
                   f"validación ({UMBRAL:.0%}), como si el modelo distinguiera las apuestas con valor. La evidencia del "
                   "proyecto no lo respalda: en el backtest 2016/17–2024/25 apostar así perdió dinero en 8 de 9 "
                   "temporadas, y la regla validada (R1) indica no apostar.")

    f1, f2, f3 = st.columns([2, 2, 1])
    ligas = f1.multiselect("Ligas", sorted(t["liga_nombre"].unique()), placeholder="Todas")
    riesgo_max = f2.slider("Riesgo máximo", 1, 10, 10)
    solo_rec = f3.checkbox("Solo recomendadas", value=False, disabled=aplicar_r1)
    v = t.copy()
    v["recomienda"] = v["recomienda"].astype(bool) & (not aplicar_r1)
    v["monto"] = np.where(v["recomienda"], (v["fraccion_banca"] * banca).round(-2), 0).astype(int)
    if ligas:
        v = v[v["liga_nombre"].isin(ligas)]
    v = v[v["riesgo"] <= riesgo_max]
    if solo_rec:
        v = v[v["recomienda"]]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Partidos", f"{len(v)}")
    k2.metric("Apuestas recomendadas", f"{int(v['recomienda'].sum())}")
    k3.metric("Monto sugerido (CLP)", f"{int(v['monto'].sum()):,}".replace(",", "."))
    k4.metric("Riesgo medio de las recomendadas", f"{v.loc[v['recomienda'], 'riesgo'].mean():.1f}".replace(".", ",")
              if v["recomienda"].any() else "—")

    coma = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")  # noqa: E731
    vista = pd.DataFrame({
        "Fecha": pd.to_datetime(v["fecha"]).dt.strftime("%d/%m") + " " + v["hora"].fillna("").astype(str).str[:5],
        "Partido": v["local"] + " – " + v["visita"],
        "Cuotas L · E · V": [f"{coma(a)} · {coma(b)} · {coma(c)}" for a, b, c in v[["b365_l", "b365_e", "b365_v"]].to_numpy()],
        "M1 L · E · V": [f"{a:.0%} · {b:.0%} · {c:.0%}" for a, b, c in v[["p_l", "p_e", "p_v"]].to_numpy()],
        "Apuesta candidata": v["candidata"] + " a " + v["cuota_candidata"].map(coma),
        "Ventaja": v["ventaja"] * 100, "Riesgo": v["riesgo"].astype(int),
        "Recomendación": np.where(v["recomienda"], "Apostar", "No apostar"), "Monto (CLP)": v["monto"],
        "Liga": v["liga_nombre"],
    })
    if demo:
        vista["Resultado real"] = v["marcador"] + " (" + v["resultado_real"].str.lower() + ")"

    def color_riesgo(x):
        tono = "26, 127, 55" if x <= 3 else ("191, 135, 0" if x <= 6 else "207, 34, 46")
        return f"background-color: rgba({tono}, 0.16)"

    estilo = (vista.style.map(lambda x: "color: #1a7f37; font-weight: 600" if x == "Apostar" else "",
                              subset=["Recomendación"])
              .map(color_riesgo, subset=["Riesgo"]))
    st.dataframe(estilo, hide_index=True, width="stretch", column_config={
        "Fecha": st.column_config.TextColumn("Fecha", help="Día y hora de inicio publicados por football-data.co.uk, "
                                                          "que no indica la zona horaria."),
        "Cuotas L · E · V": st.column_config.TextColumn(help="Cuotas de Bet365 para local, empate y visita."),
        "M1 L · E · V": st.column_config.TextColumn(help="Probabilidades de M1 LSTM, el mejor modelo según la "
                                                         "validación 2024/25."),
        "Apuesta candidata": st.column_config.TextColumn(help="El resultado con mayor ventaja según M1, y su cuota."),
        "Ventaja": st.column_config.NumberColumn(format="%+.1f%%", help="Probabilidad de M1 × cuota − 1: lo que M1 "
                                                 "espera ganar por cada peso apostado, si sus probabilidades fueran "
                                                 "correctas."),
        "Riesgo": st.column_config.NumberColumn("Riesgo (1–10)", format="%d",
                                                help="Probabilidad de perder la apuesta candidata en el escenario más "
                                                     "pesimista entre M1, M2, M3 y el mercado: 1 es menos de 10%; "
                                                     "10, más de 90%. Verde 1–3, ámbar 4–6, rojo 7–10."),
        "Monto (CLP)": st.column_config.NumberColumn(format="$%d", help="Un cuarto de Kelly con tope de 2% de la "
                                                     "banca indicada en la barra lateral."),
    })

    st.subheader("Detalle de un partido")
    if not len(v):
        st.caption("Ningún partido cumple los filtros.")
    else:
        opciones = list(v.index)
        primera = int(np.flatnonzero(v["recomienda"].to_numpy())[0]) if v["recomienda"].any() else 0
        idx = st.selectbox("Partido", opciones, index=primera, format_func=lambda i: (
            f"{pd.Timestamp(v.at[i, 'fecha']):%d/%m} · {v.at[i, 'local']} – {v.at[i, 'visita']} ({v.at[i, 'liga_nombre']})"))
        r = v.loc[idx]
        fuentes = [("M1 LSTM", "", "#0068C9"), ("M2 Poisson dinámico", "m2_", "#83C9FF"),
                   ("M3 Random Forest", "m3_", "#29B09D"), ("Mercado (Bet365 sin margen)", "mercado_", "#7D7D7D")]
        fig = go.Figure()
        for nombre, pref, color in fuentes:
            fig.add_bar(name=nombre, x=["Local", "Empate", "Visita"], marker_color=color,
                        y=[r[f"{pref}p_l"], r[f"{pref}p_e"], r[f"{pref}p_v"]])
        fig.update_layout(barmode="group", yaxis_tickformat=".0%", height=320, margin=dict(t=40, b=10),
                          title=f"{r['local']} – {r['visita']}: probabilidades por modelo", legend_title_text="")
        c1, c2 = st.columns([3, 2])
        c1.plotly_chart(fig, width="stretch")
        dec = lambda x, d=0: f"{x:.{d}%}".replace(".", ",")  # noqa: E731
        lineas = [
            f"**Apuesta candidata:** {r['candidata'].lower()} a {r['cuota_candidata']:.2f}".replace(".", ",") + ".",
            f"**Ventaja según M1:** {dec(r['p_candidata'], 1)} × {r['cuota_candidata']:.2f}".replace(".", ",")
            + f" − 1 = {r['ventaja']:+.1%}".replace(".", ",") + ".",
            f"**Riesgo {int(r['riesgo'])}/10:** el escenario más pesimista es el de {r['fuente_pesimista']}, que le da "
            f"{dec(r['p_pesimista'])} de ganar; es decir, {dec(1 - r['p_pesimista'])} de perderla.",
        ]
        if aplicar_r1:
            lineas.append("**Recomendación:** no apostar (regla R1 activa).")
        elif r["recomienda"]:
            lineas.append(f"**Recomendación:** apostar {int(r['monto']):,} CLP".replace(",", ".")
                          + f" ({dec(r['fraccion_banca'], 1)} de la banca: un cuarto de Kelly, con tope de 2%).")
        else:
            lineas.append(f"**Recomendación:** no apostar; la ventaja no llega al umbral de {UMBRAL:.0%}.")
        if demo:
            lineas.append(f"**Resultado real:** {r['marcador']} ({r['resultado_real'].lower()}).")
        c2.markdown("\n\n".join(lineas))

    with st.expander("Cómo se calculan el riesgo y la recomendación"):
        st.markdown(
            "- **Probabilidades:** M1 LSTM, el modelo elegido en la validación 2024/25. M2 y M3 se usan para el "
            "riesgo. Ningún modelo se reentrena: los resultados nuevos solo actualizan sus estados.\n"
            "- **Apuesta candidata y ventaja:** el resultado con mayor ventaja = probabilidad de M1 × cuota − 1.\n"
            f"- **Recomendación:** apostar si la ventaja supera {UMBRAL:.0%}, el umbral elegido en la validación; monto "
            "de un cuarto de Kelly con tope de 2% de la banca.\n"
            "- **Riesgo (1–10):** ⌈10 × probabilidad de perder⌉, con la menor de las probabilidades de ganar que dan "
            "M1, M2, M3 y el mercado. Es el criterio maxmin para decidir con varios modelos plausibles (Gilboa y "
            "Schmeidler, 1989): ante la duda, se mira el escenario menos favorable.")
        val = cargar_tabla("riesgo_validacion") if "riesgo_validacion" in set(
            db.leer("select table_name from information_schema.tables")["table_name"]) else None
        if val is not None and len(val):
            st.markdown("**Validación con pronósticos fuera de muestra (2015/16–2024/25):** la pérdida real sube con "
                        "el índice y coincide con la probabilidad pesimista; la de M1 la subestima (las ventajas "
                        "grandes son, sobre todo, errores del modelo).")
            st.dataframe(pd.DataFrame({
                "Riesgo": val["riesgo"], "Apuestas candidatas": val["apuestas"],
                "Pérdida real": val["perdida_real"] * 100, "Pérdida esperada (pesimista)": val["perdida_pesimista"] * 100,
                "Pérdida esperada según M1": val["perdida_m1"] * 100, "Cuota media": val["cuota_media"],
            }), hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.1f%%") for c in
                ["Pérdida real", "Pérdida esperada (pesimista)", "Pérdida esperada según M1"]} | {
                "Cuota media": st.column_config.NumberColumn(format="%.2f")})

# ------------------------------------------------------------------------------------------- Tablero de BI
elif pagina == "Tablero de BI":
    tablero_bi.mostrar()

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
