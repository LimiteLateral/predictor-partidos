/* Datos calculados, dibujos, filtros y pestañas del tablero. */

dash.loader("partidos", {
  description: "El archivo guarda los nombres de columna una vez y cada partido como una lista de valores; esto arma una fila por partido.",
  fn: ({answer}) => ({
    columns: answer.columns,
    rows: answer.data.map((fila) => Object.fromEntries(answer.columns.map((columna, i) => [columna, fila[i]]))),
  }),
});

dash.calc("alertas_monitoreo", {
  inputs: ["monitoreo"],
  title: "Días con alerta en 2025/26",
  description: "Días en que la distancia móvil entre el modelo de decisión y el mercado superó el umbral de alerta.",
  fn: (monitoreo) => monitoreo.filter((dia) => dia.alerta === true).length,
});

dash.calc("apostar_siempre", {
  inputs: ["regla_backtest"],
  title: "Apostar siempre con el umbral elegido",
  description: "Temporadas del backtest, cuántas habrían perdido dinero, ganancia total y temporadas en que apostó la regla vigente.",
  fn: (regla_backtest) => [{
    temporadas: regla_backtest.length,
    con_perdida: regla_backtest.filter((t) => t.ganancia_si_apuesta < 0).length,
    ganancia_total: regla_backtest.reduce((suma, t) => suma + t.ganancia_si_apuesta, 0),
    apuesta_regla_vigente: regla_backtest.filter((t) => t.apostar_r1 === true).length,
  }],
});

dash.calc("partidos_filtrados", {
  inputs: ["partidos"],
  title: "Partidos con los filtros elegidos",
  description: "Cuántos partidos cumplen la temporada, la liga y el equipo elegidos en la pestaña Partidos.",
  fn: (partidos) => {
    const f = dash.params();
    const temporada = f.temporada || "2026/27";
    return partidos.filter((p) => p.temporada === temporada && (!f.liga || p.liga === f.liga)
      && (!f.equipo || p.local === f.equipo || p.visita === f.equipo)).length;
  },
});

(function () {
  const {f, donde, valor, preparar, color, COLOR_MODELO} = window.PP;
  const ok = (id) => dash.data(id).status === "ok";
  const filas = (id) => dash.data(id).data || [];
  const PROD = "Producción (modelo elegido cada año)";

  function mejorPrueba() {
    const prueba = filas("metricas_modelos").filter((r) => r.etapa === "Prueba");
    const mejor = prueba.filter((r) => r.rol !== "Referencia").sort((a, b) => a.rps - b.rps)[0];
    const mercado = prueba.find((r) => r.rol === "Referencia");
    return {mejor, mercado};
  }
  const marcaModelo = (r) => donde({modelo: r.modelo, temporada: r.temporada});

  /* ------------------------------------------------------------------ cabecera */
  dash.draw("lead-modelo", (el) => valor(el, "metricas_modelos", () => {
    const {mejor} = mejorPrueba();
    return mejor && {texto: mejor.modelo, source: "metricas_modelos", field: "modelo", where: marcaModelo(mejor)};
  }));
  dash.draw("lead-rps", (el) => valor(el, "metricas_modelos", () => {
    const {mejor} = mejorPrueba();
    return mejor && {texto: f.rps(mejor.rps), source: "metricas_modelos", field: "rps", where: marcaModelo(mejor)};
  }));
  dash.draw("lead-mercado", (el) => valor(el, "metricas_modelos", () => {
    const {mercado} = mejorPrueba();
    return mercado && {texto: f.rps(mercado.rps), source: "metricas_modelos", field: "rps", where: marcaModelo(mercado)};
  }));
  dash.draw("lead-decision", (el) => {
    const d = dash.data("decision");
    if (d.status !== "ok" || !d.data.length) return;
    const apostar = d.data[0].apostar === true;
    document.querySelectorAll("[data-caso]").forEach((s) => { s.hidden = (s.dataset.caso === "apostar") !== apostar; });
  });

  /* ------------------------------------------------------------------ resumen */
  dash.draw("kpi-mejor-rps", (el) => valor(el, "metricas_modelos", () => {
    const {mejor} = mejorPrueba();
    return mejor && {texto: f.rps(mejor.rps), source: "metricas_modelos", field: "rps", where: marcaModelo(mejor)};
  }));
  dash.draw("kpi-mejor-nombre", (el) => valor(el, "metricas_modelos", () => {
    const {mejor} = mejorPrueba();
    return mejor && {texto: mejor.modelo, source: "metricas_modelos", field: "modelo", where: marcaModelo(mejor)};
  }));
  dash.draw("kpi-brecha-valor", (el) => valor(el, "metricas_modelos", () => {
    const {mejor} = mejorPrueba();
    return mejor && {texto: f.dif(mejor.brecha_mercado), source: "metricas_modelos", field: "brecha_mercado", where: marcaModelo(mejor),
      clase: mejor.brecha_mercado > 0 ? "pp-malo" : "pp-bueno"};
  }));
  dash.draw("kpi-mercado-rps", (el) => valor(el, "metricas_modelos", () => {
    const {mercado} = mejorPrueba();
    return mercado && {texto: f.rps(mercado.rps), source: "metricas_modelos", field: "rps", where: marcaModelo(mercado)};
  }));

  const decision = () => filas("decision")[0];
  dash.draw("kpi-recomendacion-valor", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().recomendacion, source: "decision", field: "recomendacion", row: 0}));
  dash.draw("kpi-modelo-decision", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().modelo, source: "decision", field: "modelo", row: 0}));
  dash.draw("kpi-regla", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().regla, source: "decision", field: "regla", row: 0}));

  const produccion = () => filas("regla_resumen").find((r) => r.procedimiento === PROD);
  const marcaProd = donde({procedimiento: PROD});
  dash.draw("kpi-backtest-ganancia", (el) => valor(el, "regla_resumen", () => produccion() &&
    {texto: f.u(produccion().ganancia_r0), source: "regla_resumen", field: "ganancia_r0", where: marcaProd,
      clase: produccion().ganancia_r0 < 0 ? "pp-malo" : "pp-bueno"}));
  dash.draw("kpi-backtest-apuestas", (el) => valor(el, "regla_resumen", () => produccion() &&
    {texto: f.ent(produccion().apuestas_r0), source: "regla_resumen", field: "apuestas_r0", where: marcaProd}));
  dash.draw("kpi-backtest-r1", (el) => valor(el, "regla_resumen", () => produccion() &&
    {texto: f.ent(produccion().apuestas_r1), source: "regla_resumen", field: "apuestas_r1", where: marcaProd}));

  const datos = () => filas("resumen_datos")[0];
  dash.draw("kpi-partidos", (el) => valor(el, "resumen_datos", () => datos() &&
    {texto: f.ent(datos().partidos), source: "resumen_datos", field: "partidos", row: 0}));
  dash.draw("kpi-ligas", (el) => valor(el, "resumen_datos", () => datos() &&
    {texto: f.ent(datos().ligas), source: "resumen_datos", field: "ligas", row: 0}));
  dash.draw("kpi-desde", (el) => valor(el, "resumen_datos", () => datos() &&
    {texto: datos().desde, source: "resumen_datos", field: "desde", row: 0}));
  dash.draw("kpi-hasta", (el) => valor(el, "resumen_datos", () => datos() &&
    {texto: datos().hasta, source: "resumen_datos", field: "hasta", row: 0}));

  dash.draw("ch-rps", (el) => {
    if (!preparar(el, "metricas_modelos")) return;
    const d = filas("metricas_modelos");
    const porModelo = d3.group(d, (r) => r.modelo);
    const tabla = [...porModelo].map(([modelo, rs]) => {
      const a = rs.find((r) => r.etapa === "Validación"), b = rs.find((r) => r.etapa === "Prueba");
      return {modelo, a: a && a.rps, b: b && b.rps, destacar: (b || a).rol === "Referencia",
        tip: [modelo, `Validación 2024/25: ${a ? f.rps(a.rps) : "—"}`, `Prueba 2025/26: ${b ? f.rps(b.rps) : "—"}`,
          b && b.rol !== "Referencia" ? `Distancia con el mercado en la prueba: ${f.dif(b.brecha_mercado)}` : null]};
    }).filter((r) => r.a != null && r.b != null).sort((p, q) => p.b - q.b);
    PP.puntosModelos(el, {filas: tabla, colores: [color(0), color(1)], formatoEje: f.eje,
      aria: "RPS de cada modelo en la validación 2024/25 y la prueba 2025/26, ordenados de menor a mayor RPS en la prueba."});
  });

  /* ------------------------------------------------------------------ modelos */
  dash.draw("ch-brecha", (el) => {
    if (!preparar(el, "brecha_temporada")) return;
    const d = filas("brecha_temporada");
    const temporadas = [...new Set(d.map((r) => r.temporada))].sort();
    const series = [...d3.group(d, (r) => r.modelo)].map(([modelo, rs]) => ({
      nombre: modelo, color: color(COLOR_MODELO[modelo] ?? 4),
      puntos: rs.sort((a, b) => a.temporada.localeCompare(b.temporada)).map((r) => ({x: r.temporada, y: r.brecha,
        tip: [`${modelo}, ${r.temporada}`, `RPS ${f.rps(r.rps)} frente a ${f.rps(r.rps_mercado)} del mercado`,
          `Distancia: ${f.dif(r.brecha)}`, `${f.ent(r.partidos)} partidos`]})),
    }));
    PP.lineas(el, {series, x: {tipo: "punto", dominio: temporadas}, y: {formato: f.dif, incluirCero: true}, marcadores: true,
      refs: [{y: 0, etiqueta: "mercado"}],
      aria: "Distancia de RPS entre cada modelo y el mercado por temporada, de 2015/16 a 2024/25; todas las líneas quedan sobre cero."});
  });

  dash.draw("ch-liga", (el) => {
    if (!preparar(el, "por_liga")) return;
    const d = filas("por_liga").filter((r) => r.rol !== "Referencia");
    const ligas = ["Premier League", "LaLiga", "Serie A", "Bundesliga", "Ligue 1"].filter((l) => d.some((r) => r.liga === l));
    const prom = d3.rollup(d, (v) => d3.mean(v, (r) => r.brecha), (r) => r.modelo);
    const modelos = [...prom.keys()].sort((a, b) => prom.get(a) - prom.get(b));
    const mercado = new Map(filas("por_liga").filter((r) => r.rol === "Referencia").map((r) => [r.liga, r.rps]));
    PP.mapaCalor(el, {filas: modelos, columnas: ligas, colorPositivo: "var(--cds-chart-status-critical)", colorNegativo: "var(--color-ok)",
      celdas: d.map((r) => ({fila: r.modelo, col: r.liga, v: r.brecha, texto: f.mil(r.brecha),
        tip: [`${r.modelo} · ${r.liga}`, `RPS ${f.rps(r.rps)} frente a ${f.rps(mercado.get(r.liga))} del mercado`,
          `Distancia: ${f.mil(r.brecha)} milésimas`, `${f.ent(r.partidos)} partidos`]})),
      aria: "Distancia de RPS con el mercado de cada modelo en cada liga en la prueba 2025/26, en milésimas."});
  });

  const COL_HIP = [
    {campo: "hipotesis"}, {campo: "comparacion", clase: "pp-ancho"}, {campo: "temporada"},
    {campo: "efecto", clase: "n", fmt: (v, r) => r.hipotesis === "H4" ? f.dif3(v) : f.dif(v)},
    {campo: "p", clase: "n", fmt: f.p}, {campo: "p_holm", clase: "n", fmt: f.p},
    {campo: "se_cumple", claseCelda: (r) => r.se_cumple === "Sí" ? "pp-bueno" : null},
  ];
  dash.draw("tb-hipotesis", (tb) => {
    const st = PP.estado("hipotesis");
    if (st === "error") return PP.filaError(tb, COL_HIP.length, "No se pudieron cargar las pruebas.");
    if (st !== "ok") return tb.replaceChildren();
    PP.filasTabla(tb, filas("hipotesis"), COL_HIP, "id");
  });

  dash.draw("ch-amplitud", (el) => {
    if (!preparar(el, "amplitud")) return;
    const d = filas("amplitud");
    const ventanas = [...new Set(d.slice().sort((a, b) => a.orden - b.orden).map((r) => r.ventana))];
    const modelos = ["M1 LSTM", "M2 Poisson dinámico", "M3 Random Forest"].filter((m) => d.some((r) => r.modelo === m));
    const elegidas = modelos.map((m) => `${m}: ${(d.find((r) => r.modelo === m && r.elegida) || {}).ventana || "ninguna"}`).join("; ");
    PP.mapaCalor(el, {filas: ventanas, columnas: modelos, colorPositivo: "var(--cds-chart-status-critical)", colorNegativo: "var(--color-ok)",
      celdas: d.map((r) => ({fila: r.ventana, col: r.modelo, v: r.diferencia * 1000, neutro: r.es_base, marcar: r.elegida,
        texto: r.es_base ? "base" : f.mil(r.diferencia),
        tip: [`${r.modelo} · ${r.ventana}`, r.es_base ? `Ventana de la v1.0 (${r.perdida})` : `Cambio: ${f.mil(r.diferencia)} milésimas de ${r.perdida}, p = ${f.p(r.p)}`,
          r.elegida ? "Elegida por la regla" : null]})),
      aria: `Cambio en la pérdida de validación según la ventana de temporadas, por modelo. Elegidas: ${elegidas}.`});
  });

  /* ------------------------------------------------------------------ apuestas */
  dash.draw("kpi-cond-a", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().cond_a ? "Sí" : "No", source: "decision", field: "cond_a", row: 0}));
  dash.draw("kpi-p-a", (el) => valor(el, "decision", () => decision() &&
    {texto: f.p(decision().p_superioridad), source: "decision", field: "p_superioridad", row: 0}));
  dash.draw("kpi-kelly", (el) => valor(el, "decision", () => decision() &&
    {texto: f.dif(decision().crecimiento_teorico), source: "decision", field: "crecimiento_teorico", row: 0}));
  dash.draw("kpi-cond-b", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().cond_b ? "Sí" : "No", source: "decision", field: "cond_b", row: 0}));
  dash.draw("kpi-p-b", (el) => valor(el, "decision", () => decision() &&
    {texto: f.p(decision().p_reality_check), source: "decision", field: "p_reality_check", row: 0}));

  const siempre = () => (dash.data("apostar_siempre").data || [])[0];
  dash.draw("kpi-siempre-perdidas", (el) => valor(el, "apostar_siempre", () => siempre() &&
    {texto: f.ent(siempre().con_perdida), source: "apostar_siempre", field: "con_perdida", row: 0}));
  dash.draw("kpi-siempre-total", (el) => valor(el, "apostar_siempre", () => siempre() &&
    {texto: f.ent(siempre().temporadas), source: "apostar_siempre", field: "temporadas", row: 0}));
  dash.draw("kpi-siempre-ganancia", (el) => valor(el, "apostar_siempre", () => siempre() &&
    {texto: f.u(siempre().ganancia_total), source: "apostar_siempre", field: "ganancia_total", row: 0}));
  dash.draw("n-r1", (el) => valor(el, "apostar_siempre", () => siempre() &&
    {texto: f.ent(siempre().apuesta_regla_vigente), source: "apostar_siempre", field: "apuesta_regla_vigente", row: 0}));

  dash.draw("ch-banca-temporadas", (el) => {
    if (!preparar(el, "regla_backtest")) return;
    const d = filas("regla_backtest").slice().sort((a, b) => a.temporada.localeCompare(b.temporada));
    PP.barrasBase(el, {base: 100, etiquetaBase: "inicio: 100", formatoEje: f.ejeInt, formatoValor: f.banca,
      filas: d.map((r) => ({etiqueta: r.temporada, v: r.banca_si_apuesta, destacar: r.apostar_r0 === true,
        tip: [`${r.temporada} · ${r.modelo}`, `Umbral ${f.pct0(r.umbral)}: ${f.ent(r.apuestas_si_apuesta)} apuestas, ROI ${f.pctS(r.roi_si_apuesta)}`,
          `Banca final: ${f.banca(r.banca_si_apuesta)}`, r.apostar_r0 ? "La regla anterior apostó" : "La regla anterior no apostó",
          r.apostar_r1 ? "La regla vigente apostó" : "La regla vigente no apostó"]})),
      aria: "Banca al final de cada temporada de 2016/17 a 2024/25 si se apostara con el umbral elegido; casi todas terminan bajo 100."});
  });

  dash.draw("ch-ventaja", (el) => {
    if (!preparar(el, "ventaja_realizada")) return;
    const d = filas("ventaja_realizada");
    const series = [...d3.group(d, (r) => r.modelo)].map(([modelo, rs]) => ({
      nombre: modelo, color: color(COLOR_MODELO[modelo] ?? 4),
      puntos: rs.slice().sort((a, b) => a.ventaja_estimada - b.ventaja_estimada).map((r) => ({x: r.ventaja_estimada, y: r.roi_realizado,
        tip: [`${modelo} · ventaja ${r.tramo}`, `Ventaja estimada media: ${f.pctS(r.ventaja_estimada)}`,
          `Ganancia realizada por apuesta: ${f.pctS(r.roi_realizado)}`, `${f.ent(r.apuestas)} apuestas, cuota media ${f.dos(r.cuota_media)}`]})),
    }));
    PP.lineas(el, {series, x: {tipo: "lineal", formato: f.ejePct}, y: {formato: f.ejePct, incluirCero: true}, marcadores: true, diagonal: true,
      refs: [{y: 0, etiqueta: "sin ganancia"}],
      aria: "Ganancia realizada por apuesta según la ventaja estimada por cada modelo; todas las ganancias son negativas, lejos de la diagonal."});
  });

  dash.draw("bp-modelo", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().modelo, source: "decision", field: "modelo", row: 0}));
  dash.draw("bp-umbral", (el) => valor(el, "decision", () => decision() &&
    {texto: f.pct0(decision().umbral), source: "decision", field: "umbral", row: 0}));
  dash.draw("banca-final", (el) => valor(el, "banca_prueba", () => {
    const d = filas("banca_prueba");
    return d.length && {texto: f.banca(d[d.length - 1].banca), source: "banca_prueba", field: "banca", row: d.length - 1};
  }));
  dash.draw("ch-banca-prueba", (el) => {
    if (!preparar(el, "banca_prueba")) return;
    const d = filas("banca_prueba");
    const puntos = d.map((r) => ({x: PP.fecha(r.fecha), y: r.banca,
      tip: [f.fecha(PP.fecha(r.fecha)), `Banca: ${f.banca(r.banca)}`, `${f.ent(r.apuestas)} apuestas en la fecha`]}));
    PP.lineas(el, {alto: 220, series: [{nombre: "Banca", color: "var(--cds-chart-status-critical)", puntos}],
      x: {tipo: "tiempo", formato: f.mes}, y: {formato: f.ejeInt}, refs: [{y: 100, etiqueta: "inicio: 100"}],
      aria: "Banca a lo largo de 2025/26 con la regla anterior: baja de 100 a menos de la mitad."});
  });

  const sino = (v) => v === true ? "Apuesta" : "No apuesta";
  const COL_REGLA = [
    {campo: "temporada"}, {campo: "modelo"}, {campo: "umbral", clase: "n", fmt: f.pct0},
    {campo: "apostar_r0", fmt: sino}, {campo: "apostar_r1", fmt: sino},
    {campo: "p_superioridad", clase: "n", fmt: f.p}, {campo: "p_reality_check", clase: "n", fmt: f.p},
    {campo: "apuestas_si_apuesta", clase: "n", fmt: f.ent},
    {campo: "roi_si_apuesta", clase: "n", fmt: f.pctS, claseCelda: (r) => r.roi_si_apuesta < 0 ? "pp-malo" : "pp-bueno"},
    {campo: "banca_si_apuesta", clase: "n", fmt: f.banca},
  ];
  dash.draw("tb-regla", (tb) => {
    const st = PP.estado("regla_backtest");
    if (st === "error") return PP.filaError(tb, COL_REGLA.length, "No se pudo cargar el backtest.");
    if (st !== "ok") return tb.replaceChildren();
    PP.filasTabla(tb, filas("regla_backtest").slice().sort((a, b) => a.temporada.localeCompare(b.temporada)), COL_REGLA, "temporada");
  });

  /* ------------------------------------------------------------------ monitoreo */
  dash.draw("n-alertas", (el) => valor(el, "alertas_monitoreo", () => {
    const v = dash.data("alertas_monitoreo").data;
    return v != null && {texto: f.ent(v), source: "alertas_monitoreo"};
  }));
  dash.draw("ch-monitoreo", (el) => {
    if (!preparar(el, "monitoreo")) return;
    const d = filas("monitoreo");
    const pts = (campo) => d.map((r) => ({x: PP.fecha(r.fecha), y: r[campo],
      tip: [f.fecha(PP.fecha(r.fecha)), `Modelo: ${f.rps(r.modelo)}`, `Mercado: ${f.rps(r.mercado)}`,
        `Distancia: ${f.dif(r.brecha)} (alerta sobre ${f.dif(r.umbral_alerta)})`, r.alerta ? "Alerta activa" : null]}));
    PP.lineas(el, {series: [
      {nombre: "Modelo de decisión", color: color(0), puntos: pts("modelo")},
      {nombre: "Mercado", color: color(1), puntos: pts("mercado")},
      {nombre: "Umbral de alerta", color: "var(--cds-chart-reference)", discontinua: true, ancho: 1.5,
        puntos: d.map((r) => ({x: PP.fecha(r.fecha), y: r.mercado + r.umbral_alerta}))},
    ], x: {tipo: "tiempo", formato: f.mes}, y: {formato: f.eje},
    aria: "RPS móvil de 300 partidos del modelo de decisión y del mercado en 2025/26, con el umbral de alerta."});
  });

  dash.draw("vivo-n", (el) => valor(el, "temporada_vivo", () => {
    const d = filas("temporada_vivo");
    return d.length && {texto: f.ent(d[0].partidos), source: "temporada_vivo", field: "partidos", row: 0};
  }));
  dash.draw("vivo-hasta", (el) => valor(el, "resumen_datos", () => datos() &&
    {texto: f.fecha(PP.fecha(datos().ultimo_partido)), source: "resumen_datos", field: "ultimo_partido", row: 0}));
  const COL_VIVO = [
    {campo: "modelo"}, {campo: "rol"}, {campo: "partidos", clase: "n", fmt: f.ent}, {campo: "rps", clase: "n", fmt: f.rps},
    {campo: "brecha_mercado", clase: "n", fmt: f.dif},
  ];
  dash.draw("tb-vivo", (tb) => {
    const st = PP.estado("temporada_vivo");
    if (st === "error") return PP.filaError(tb, COL_VIVO.length, "No se pudo cargar la temporada en vivo.");
    if (st !== "ok") return tb.replaceChildren();
    PP.filasTabla(tb, filas("temporada_vivo"), COL_VIVO, "modelo");
  });

  /* ------------------------------------------------------------------ partidos */
  const filtros = () => { const p = dash.params(); return {temporada: p.temporada || "2026/27", liga: p.liga || "", equipo: p.equipo || ""}; };
  const pasa = (p, q) => p.temporada === q.temporada && (!q.liga || p.liga === q.liga);

  dash.draw("pa-modelo", (el) => valor(el, "decision", () => decision() &&
    {texto: decision().modelo, source: "decision", field: "modelo", row: 0}));

  dash.draw("f-equipo", (sel) => {
    const q = filtros();
    const equipos = ok("partidos") ? [...new Set(filas("partidos").filter((p) => pasa(p, q)).flatMap((p) => [p.local, p.visita]))].sort((a, b) => a.localeCompare(b, "es")) : [];
    sel.replaceChildren(new Option("Todos", ""), ...equipos.map((e) => new Option(e, e)));
    sel.value = equipos.includes(q.equipo) ? q.equipo : "";
    sel.onchange = () => dash.setParams({equipo: sel.value || null});
  });

  dash.draw("conteo-partidos", (el) => valor(el, "partidos_filtrados", () => {
    const n = dash.data("partidos_filtrados").data;
    if (n == null) return null;
    return {texto: f.ent(n), source: "partidos_filtrados"};
  }));

  const COL_PART = [
    {campo: "fecha", fmt: (v) => f.fecha(PP.fecha(v))}, {campo: "liga"}, {campo: "local"}, {campo: "visita"}, {campo: "marcador"},
    {campo: "p_l", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Local" ? "pp-real" : null},
    {campo: "p_e", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Empate" ? "pp-real" : null},
    {campo: "p_v", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Visita" ? "pp-real" : null},
    {campo: "mercado_p_l", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Local" ? "pp-real" : null},
    {campo: "mercado_p_e", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Empate" ? "pp-real" : null},
    {campo: "mercado_p_v", clase: "n", fmt: f.pct0, claseCelda: (r) => r.resultado === "Visita" ? "pp-real" : null},
    {campo: "mejor_ventaja", clase: "n", fmt: f.pctS}, {campo: "sugerencia"},
  ];
  dash.draw("tb-partidos", (tb) => {
    const st = PP.estado("partidos");
    if (st === "error") return PP.filaError(tb, COL_PART.length, "No se pudieron cargar los partidos.");
    if (st !== "ok") return tb.replaceChildren();
    const q = filtros();
    const sel = filas("partidos").filter((p) => pasa(p, q) && (!q.equipo || p.local === q.equipo || p.visita === q.equipo));
    if (!sel.length) return PP.filaError(tb, COL_PART.length, "Ningún partido con estos filtros.");
    PP.filasTabla(tb, sel.slice(0, 100), COL_PART, "partido_id");
  });

  /* ------------------------------------------------------------------ controles (solo escuchan) */
  const selTemporada = document.querySelectorAll("#f-temporada");
  const selLiga = document.querySelectorAll("#f-liga");
  function reflejar() {
    const q = filtros();
    selTemporada.forEach((s) => { if (document.activeElement !== s) s.value = q.temporada; });
    selLiga.forEach((s) => { if (document.activeElement !== s) s.value = q.liga; });
  }
  selTemporada.forEach((s) => s.addEventListener("change", () => dash.setParams({temporada: s.value, equipo: null})));
  selLiga.forEach((s) => s.addEventListener("change", () => dash.setParams({liga: s.value || null, equipo: null})));
  document.querySelectorAll("#f-limpiar").forEach((b) => b.addEventListener("click", () => { dash.resetParams(); reflejar(); }));
  dash.onData(reflejar);

  document.querySelectorAll(".pp-sw[data-color]").forEach((sw) => {
    const c = sw.dataset.color;
    sw.style.background = c === "critico" ? "var(--cds-chart-status-critical)" : c === "suave" ? "var(--cds-chart-muted)" : color(Number(c));
  });

  /* ------------------------------------------------------------------ pestañas */
  const pestanas = document.querySelectorAll(".pp-tab[data-tab]");
  const secciones = document.querySelectorAll("section.pp-seccion");
  function abrir(id, vincular) {
    let existe = false;
    secciones.forEach((s) => { if (s.id === id) existe = true; });
    if (!existe) return;
    secciones.forEach((s) => { s.hidden = s.id !== id; });
    pestanas.forEach((t) => { t.setAttribute("aria-selected", String(t.dataset.tab === id)); });
    if (vincular) dash.setLink(id);
  }
  pestanas.forEach((t) => t.addEventListener("click", () => abrir(t.dataset.tab, true)));
  const inicial = (location.hash || "").replace("#", "");
  if (inicial) abrir(inicial, false);

  let abierta = null;
  window.addEventListener("beforeprint", () => {
    if (abierta === null) secciones.forEach((s) => { if (!s.hidden) abierta = s.id; });
    secciones.forEach((s) => { s.hidden = false; });
  });
  window.addEventListener("afterprint", () => { if (abierta) abrir(abierta, false); abierta = null; });
})();
