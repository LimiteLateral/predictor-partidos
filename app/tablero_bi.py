"""Página Tablero de BI de la app: la representación final de la respuesta al problema.

Lee solo los 14 archivos JSON de reportes/tablero/ que exporta el notebook 08 (predictor/tablero.py), así que
no consulta la base en vivo. Cada sección tiene un desplegable "Origen de los datos" con el código que generó
su tabla y la tabla de la base de la que sale.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from predictor import tablero

COLOR = {"M1 LSTM": "#264917", "M2 Poisson dinámico": "#36721B", "M3 Random Forest": "#8DB07A",
         "Fusión M1+M2+M3": "#4B5563", "Dixon–Coles con pesos": "#9CA3AF", "Dixon–Coles estático": "#C7CCD1",
         "Elo": "#6B7280", "Mercado (Bet365)": "#111111"}
ROJO, VERDE, GRIS = "#C0392B", "#36721B", "#C7CCD1"


@st.cache_data
def _leer(nombre: str):
    return tablero.leer(nombre)


def _tabla(nombre: str) -> pd.DataFrame:
    return _leer(nombre)[0]


def num(x, decimales: int = 0) -> str:
    """Número con coma decimal y punto de miles."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    return f"{x:,.{decimales}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def pct(x, decimales: int = 0) -> str:
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else num(100 * x, decimales) + "%"


def valor_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "p > 0,999" if p > 0.999 else ("p < 0,001" if p < 0.001 else f"p = {num(p, 3)}")


def _figura(fig, alto: int = 380, leyenda_abajo: bool = False):
    leyenda = dict(orientation="h", x=0, y=-0.25, yanchor="top", title=None) if leyenda_abajo else \
        dict(orientation="h", x=0, y=1.02, yanchor="bottom", title=None)
    fig.update_layout(height=alto, separators=",.", margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white",
                      legend=leyenda)
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#ECEFF1")
    st.plotly_chart(fig, width="stretch")


def origen(*nombres: str):
    """Muestra de dónde sale cada tabla: el código que la generó y su entrada en la base."""
    with st.expander("Origen de los datos"):
        for nombre in nombres:
            for item in _leer(nombre)[1]:
                if item.get("type") == "code":
                    st.markdown(f"**`reportes/tablero/{nombre}.json`** · {item['label']}")
                    st.code(item["value"], language=item.get("lang", "python"))
                else:
                    st.caption(f"{item['label']}: {item['value']}")


def _mejor_y_mercado():
    m = _tabla("metricas_modelos")
    prueba = m[m.etapa == "Prueba"]
    mejor = prueba[prueba.rol != "Referencia"].sort_values("rps").iloc[0]
    mercado = prueba[prueba.rol == "Referencia"].iloc[0]
    return mejor, mercado


# ------------------------------------------------------------------------------------------------- pestañas
def _resumen():
    mejor, mercado = _mejor_y_mercado()
    d = _tabla("decision").iloc[0]
    prod = _tabla("regla_resumen").iloc[0]
    datos = _tabla("resumen_datos").iloc[0]
    c = st.columns(5)
    c[0].metric("Mejor RPS en la prueba", num(mejor.rps, 4), help="Prueba 2025/26; menor es mejor")
    c[0].caption(mejor.modelo)
    c[1].metric("Distancia con el mercado", "+" + num(mejor.rps - mercado.rps, 4), delta="peor que el mercado",
                delta_color="off")
    c[1].caption(f"RPS del mercado (Bet365 sin margen): {num(mercado.rps, 4)}")
    c[2].metric("Recomendación", d.recomendacion)
    c[2].caption(f"Modelo de decisión: {d.modelo} · regla {d.regla}")
    c[3].metric("Regla anterior", f"{num(prod.ganancia_r0, 0)} u.", help="Backtest 2016/17–2024/25, unidades ganadas")
    c[3].caption(f"Backtest 2016/17–2024/25: {num(prod.apuestas_r0)} apuestas, ROI {pct(prod.roi_r0)}; regla "
                 f"vigente: {num(prod.apuestas_r1)} apuestas")
    c[4].metric("Partidos en la base", num(datos.partidos))
    c[4].caption(f"{datos.ligas} ligas, {datos.equipos} equipos, de {datos.desde} a {datos.hasta}")

    st.subheader("Error de pronóstico por modelo: validación y prueba")
    st.caption("El RPS (ranked probability score) mide cuánto se alejan las probabilidades de local, empate y visita "
               "del resultado real: 0 es perfecto y menor es mejor. La validación 2024/25 se usó para elegir; la "
               "prueba 2025/26 se usó una sola vez, con todo fijado antes.")
    m = _tabla("metricas_modelos").copy()
    m["etapa"] = m.etapa.map({"Validación": "Validación 2024/25", "Prueba": "Prueba 2025/26"}).fillna(m.etapa)
    orden = m[m.etapa == "Prueba 2025/26"].sort_values("rps").modelo.tolist()
    fig = px.bar(m, x="rps", y="modelo", color="etapa", barmode="group", orientation="h",
                 category_orders={"modelo": orden, "etapa": ["Validación 2024/25", "Prueba 2025/26"]},
                 color_discrete_map={"Validación 2024/25": GRIS, "Prueba 2025/26": "#264917"},
                 labels={"rps": "RPS (menor es mejor)", "modelo": "", "etapa": ""}, text=m.rps.map(lambda v: num(v, 4)))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(range=[0.19, m.rps.max() + 0.004])
    _figura(fig, 460)
    origen("metricas_modelos", "decision", "regla_resumen", "resumen_datos")


def _modelos():
    st.subheader("Distancia con el mercado, temporada por temporada")
    st.caption("Diferencia de RPS entre cada modelo y el mercado en los mismos partidos, en milésimas. Cada temporada "
               "se pronosticó con el modelo estimado solo con temporadas anteriores. Sobre cero, el modelo pronostica "
               "peor que el mercado.")
    b = _tabla("brecha_temporada").copy()
    b["milesimas"] = 1000 * b.brecha
    fig = px.line(b, x="temporada", y="milesimas", color="modelo", markers=True, color_discrete_map=COLOR,
                  labels={"milesimas": "milésimas de RPS sobre el mercado", "temporada": "", "modelo": ""})
    fig.add_hline(y=0, line_dash="dash", line_color="#111111", annotation_text="mercado")
    _figura(fig)

    st.subheader("Distancia con el mercado por liga, prueba 2025/26")
    st.caption("Milésimas de RPS sobre el mercado en cada liga; más intenso, más lejos del mercado.")
    pl = _tabla("por_liga")
    pl = pl[pl.rol != "Referencia"]
    ancha = (1000 * pl.pivot(index="modelo", columns="liga", values="brecha"))
    ancha = ancha.loc[ancha.mean(axis=1).sort_values().index]
    fig = px.imshow(ancha, text_auto=".1f", color_continuous_scale=["#FFFFFF", "#F5B7B1", ROJO], aspect="auto",
                    labels={"color": "milésimas", "x": "", "y": ""})
    _figura(fig, 360)

    st.subheader("Pruebas de hipótesis")
    st.caption("Efecto: en H1 a H3, diferencia de RPS en la prueba 2025/26 (negativa favorece al primer modelo); en "
               "H4, coeficiente del modelo junto al mercado (positivo indicaría información que el precio no tiene). "
               "Se cumple con p < 0,05, corregido por Holm en H1 a H3.")
    h = _tabla("hipotesis")
    preguntas = h.drop_duplicates("hipotesis")[["hipotesis", "pregunta"]]
    st.markdown("  \n".join(f"**{r.hipotesis}:** {r.pregunta}." for r in preguntas.itertuples()))
    st.dataframe(pd.DataFrame({
        "Hipótesis": h.hipotesis, "Comparación": h.comparacion, "Temporada": h.temporada,
        "Efecto": h.efecto.map(lambda v: num(v, 4)), "p": h.p.map(lambda v: num(v, 3)),
        "p con Holm": h.p_holm.map(lambda v: num(v, 3)), "¿Se cumple?": h.se_cumple,
    }), hide_index=True, width="stretch", height=35 * (len(h) + 1) + 3,
        column_config={"Hipótesis": st.column_config.TextColumn(width="small"),
                       "Comparación": st.column_config.TextColumn(width="large")})

    st.subheader("Cuántas temporadas de historia usar")
    st.caption("Cambio en la pérdida de validación (promedio de 2022/23 a 2024/25, en milésimas) al usar otra ventana "
               "en vez de la de la v1.0. Negativo (verde), la ventana mejora. M1 y M2 se miden con la verosimilitud "
               "negativa del marcador y M3 con log-loss. «10 pond.» son 10 temporadas ponderadas por antigüedad (vida media "
               "de 3). La ventana elegida por la regla está marcada con ★.")
    a = _tabla("amplitud").sort_values(["modelo", "orden"]).copy()
    a["milesimas"] = 1000 * a.diferencia
    a["signo"] = np.where(a.milesimas < 0, "mejora", "empeora o igual")
    a["etiqueta"] = a.milesimas.map(lambda v: num(v, 1)) + np.where(a.elegida, " ★", "")
    a["ventana"] = a.ventana.str.replace(" temporadas", "").str.replace(" ponderadas (vida media 3)", " pond.")
    fig = px.bar(a, x="ventana", y="milesimas", color="signo", facet_col="modelo", text="etiqueta",
                 color_discrete_map={"mejora": VERDE, "empeora o igual": GRIS},
                 category_orders={"ventana": ["3", "5", "7", "10", "10 pond."]},
                 labels={"milesimas": "cambio en la pérdida (milésimas)", "ventana": "temporadas", "signo": ""})
    fig.for_each_annotation(lambda an: an.update(text=an.text.split("=")[-1]))
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_xaxes(type="category")
    _figura(fig, 440, leyenda_abajo=True)
    origen("brecha_temporada", "por_liga", "hipotesis", "amplitud")


def _apuestas():
    d = _tabla("decision").iloc[0]
    rb = _tabla("regla_backtest").sort_values("temporada")
    st.subheader("Cuándo apostar")
    st.caption("La regla vigente apuesta solo si, en la temporada de validación, (A) el modelo pronostica mejor que el "
               "mercado y (B) la ganancia del mejor umbral no se explica por haberlo elegido entre 8. La condición A "
               "viene del criterio de Kelly: con cuotas justas, la banca crece solo si las probabilidades del "
               "apostador están más cerca de la realidad que las de la casa. La B es el Reality Check de White, que "
               "corrige el sobreajuste de elegir la mejor de varias reglas con los mismos datos.")
    c = st.columns(3)
    c[0].metric("A. ¿Pronostica mejor que el mercado? (2024/25)", "Sí" if d.cond_a else "No")
    c[0].caption(f"{valor_p(d.p_superioridad)} · crecimiento teórico por apuesta {num(d.crecimiento_teorico, 4)}")
    c[1].metric("B. ¿La ganancia resiste el Reality Check? (2024/25)", "Sí" if d.cond_b else "No")
    c[1].caption(valor_p(d.p_reality_check))
    perdidas = int((rb.ganancia_si_apuesta < 0).sum())
    c[2].metric("Apostar siempre con el umbral elegido", f"{perdidas} de {len(rb)} temporadas")
    c[2].caption(f"con pérdida; ganancia total {num(rb.ganancia_si_apuesta.sum(), 0)} unidades. La regla vigente "
                 f"apostó en {int(rb.apostar_r1.sum())}.")

    st.subheader("Banca al final de cada temporada si se apostara con el umbral elegido")
    st.caption("Cada temporada empieza con 100 y apuesta un cuarto de Kelly, con tope de 2% de la banca. En rojo, las "
               "temporadas en que la regla anterior sí apostó.")
    rb2 = rb.assign(regla=np.where(rb.apostar_r0, "la regla anterior apostó", "no apostó"))
    fig = px.bar(rb2, x="temporada", y="banca_si_apuesta", color="regla", text=rb2.banca_si_apuesta.map(num),
                 color_discrete_map={"la regla anterior apostó": ROJO, "no apostó": GRIS},
                 category_orders={"temporada": rb2.temporada.tolist()},
                 labels={"banca_si_apuesta": "banca al final de la temporada", "temporada": "", "regla": ""})
    fig.add_hline(y=100, line_dash="dash", line_color=VERDE, annotation_text="inicio: 100")
    fig.update_traces(textposition="outside", cliponaxis=False)
    _figura(fig)

    st.subheader("Ventaja estimada frente a ganancia realizada")
    st.caption("Si las ventajas que calcula cada modelo fueran reales, los puntos seguirían la diagonal. Son negativas "
               "en todos los tramos: al elegir las mayores ventajas se eligen, sobre todo, los mayores errores del "
               "modelo (la maldición del optimizador). Temporadas 2015/16 a 2024/25, pronósticos fuera de muestra.")
    v = _tabla("ventaja_realizada")
    fig = px.line(v, x="ventaja_estimada", y="roi_realizado", color="modelo", markers=True, color_discrete_map=COLOR,
                  hover_data={"tramo": True, "apuestas": True},
                  labels={"ventaja_estimada": "ventaja estimada por el modelo", "roi_realizado": "ganancia real por apuesta",
                          "modelo": ""})
    tope = float(v.ventaja_estimada.max())
    fig.add_scatter(x=[0, tope], y=[0, tope], mode="lines", line=dict(dash="dash", color="#9CA3AF"),
                    name="si la ventaja fuera real")
    fig.add_hline(y=0, line_color="#111111", line_width=1)
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    _figura(fig)

    st.subheader("Qué habría pasado en 2025/26 con la regla anterior")
    bp = _tabla("banca_prueba").sort_values("fecha")
    final = bp.banca.iloc[-1] if len(bp) else 100
    st.caption(f"Para 2025/26, la regla anterior indicaba apostar con {d.modelo} y un umbral de ventaja de "
               f"{pct(d.umbral)}. Con un cuarto de Kelly, la banca habría pasado de 100 a {num(final, 0)}.")
    fig = px.line(bp, x="fecha", y="banca", labels={"banca": "banca", "fecha": ""}, color_discrete_sequence=[ROJO])
    fig.add_hline(y=100, line_dash="dash", line_color=VERDE, annotation_text="inicio: 100")
    _figura(fig, 320)

    st.subheader("Detalle del backtest")
    st.caption("Apuestas, ROI y banca final: lo que habría pasado al apostar con el umbral elegido, se apostara o no.")
    st.dataframe(pd.DataFrame({
        "Temporada": rb.temporada, "Modelo elegido": rb.modelo, "Umbral": rb.umbral.map(pct),
        "Regla anterior apuesta": np.where(rb.apostar_r0, "Sí", "No"),
        "Regla vigente apuesta": np.where(rb.apostar_r1, "Sí", "No"),
        "A: p": rb.p_superioridad.map(valor_p), "B: p": rb.p_reality_check.map(valor_p),
        "Apuestas": rb.apuestas_si_apuesta.map(num), "ROI": rb.roi_si_apuesta.map(lambda x: pct(x, 1)),
        "Banca final": rb.banca_si_apuesta.map(num),
    }), hide_index=True, width="stretch")
    origen("decision", "regla_backtest", "ventaja_realizada", "banca_prueba")


def _monitoreo():
    mon = _tabla("monitoreo").copy()
    mon["fecha"] = pd.to_datetime(mon.fecha)
    d = _tabla("decision").iloc[0]
    alertas = mon[mon.alerta]
    st.subheader("Error móvil de 300 partidos en la prueba 2025/26")
    st.caption("Promedio del RPS de los últimos 300 partidos del modelo de decisión y del mercado. La alerta se activa "
               f"si la distancia supera la normal de la validación en más de 0,004. Días con alerta: {len(alertas)}.")
    fig = go.Figure()
    fig.add_scatter(x=mon.fecha, y=mon.modelo, name=d.modelo, line=dict(color=COLOR.get(d.modelo, "#264917")))
    fig.add_scatter(x=mon.fecha, y=mon.mercado, name="Mercado (Bet365)", line=dict(color="#111111", dash="dot"))
    if len(alertas):
        fig.add_scatter(x=alertas.fecha, y=alertas.modelo, mode="markers", name="alerta",
                        marker=dict(color=ROJO, size=8))
    fig.update_yaxes(title="RPS móvil (menor es mejor)")
    _figura(fig)

    vivo = _tabla("temporada_vivo").sort_values("rps")
    datos = _tabla("resumen_datos").iloc[0]
    st.subheader("Temporada en curso 2026/27")
    n = int(vivo.partidos.max()) if len(vivo) else 0
    st.caption(f"RPS en los {n} partidos de 2026/27 que tiene la base, jugados hasta el {datos.ultimo_partido}. Con tan "
               "pocos partidos, las diferencias entre modelos todavía no se distinguen del azar: se leen al cierre de "
               "la temporada.")
    st.dataframe(pd.DataFrame({
        "Modelo": vivo.modelo, "Rol": vivo.rol, "Partidos": vivo.partidos, "RPS": vivo.rps.map(lambda v: num(v, 4)),
        "Distancia con el mercado": vivo.brecha_mercado.map(lambda v: ("+" if v > 0 else "") + num(v, 4)),
    }), hide_index=True, width="stretch")
    origen("monitoreo", "temporada_vivo", "resumen_datos")


def _partidos():
    p = _tabla("partidos")
    d = _tabla("decision").iloc[0]
    st.subheader("Pronósticos partido a partido")
    st.caption(f"Probabilidades del modelo de decisión ({d.modelo}) y del mercado para local (L), empate (E) y visita "
               "(V). Ventaja: probabilidad del modelo × cuota − 1, en el resultado más conveniente.")
    c = st.columns(3)
    temporadas = sorted(p.temporada.unique(), reverse=True)
    temporada = c[0].selectbox("Temporada", temporadas, index=0)
    liga = c[1].selectbox("Liga", ["Todas"] + sorted(p.liga.unique()))
    q = p[p.temporada == temporada]
    if liga != "Todas":
        q = q[q.liga == liga]
    equipos = sorted(set(q.local) | set(q.visita))
    equipo = c[2].selectbox("Equipo", ["Todos"] + equipos)
    if equipo != "Todos":
        q = q[(q.local == equipo) | (q.visita == equipo)]
    q = q.sort_values(["fecha", "partido_id"], ascending=False)
    st.caption(f"{num(len(q))} partidos con estos filtros; la tabla muestra hasta 100, los más recientes primero.")
    q = q.head(100)
    trio = lambda a, b, c_: [f"{pct(x)} / {pct(y)} / {pct(z)}" for x, y, z in zip(a, b, c_)]  # noqa: E731
    st.dataframe(pd.DataFrame({
        "Fecha": q.fecha, "Liga": q.liga, "Partido": q.local + " – " + q.visita, "Marcador": q.marcador,
        "Resultado": q.resultado, "Modelo L/E/V": trio(q.p_l, q.p_e, q.p_v),
        "Mercado L/E/V": trio(q.mercado_p_l, q.mercado_p_e, q.mercado_p_v),
        "Cuotas L/E/V": [f"{num(x, 2)} / {num(y, 2)} / {num(z, 2)}" for x, y, z in zip(q.b365_l, q.b365_e, q.b365_v)],
        "Ventaja": q.mejor_ventaja.map(lambda x: pct(x, 1)), "En": q.resultado_ventaja, "Sugerencia": q.sugerencia,
    }), hide_index=True, width="stretch")
    origen("partidos")


def mostrar():
    st.header("Tablero de BI: resultados de los modelos")
    mejor, mercado = _mejor_y_mercado()
    d = _tabla("decision").iloc[0]
    st.markdown(f"En la prueba 2025/26, el mejor modelo fue **{mejor.modelo}**, con un RPS de **{num(mejor.rps, 4)}**; "
                f"el del mercado fue **{num(mercado.rps, 4)}** (menor es mejor).")
    if d.apostar:
        st.success("La regla de apuesta encontró evidencia de ventaja en la validación y recomienda apostar con el "
                   "umbral elegido.")
    else:
        st.warning("Ningún modelo pronostica mejor que el mercado, así que la recomendación vigente es no apostar.")
    st.caption("Datos: copias fijas en `reportes/tablero/`, exportadas por el notebook 08. Para actualizar el tablero se "
               "vuelve a ejecutar ese notebook.")
    pestanas = st.tabs(["Resumen", "Modelos", "Apuestas", "Monitoreo", "Partidos"])
    for pestana, fn in zip(pestanas, [_resumen, _modelos, _apuestas, _monitoreo, _partidos]):
        with pestana:
            fn()
