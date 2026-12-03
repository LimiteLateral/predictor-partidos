/* Ayudas de dibujo del tablero: formatos en español, estado de los datos, marcas y gráficos con d3. */
(function () {
  const L = d3.formatLocale({decimal: ",", thousands: ".", grouping: [3], currency: ["$", ""], percent: "%"});
  const T = d3.timeFormatLocale({
    dateTime: "%A, %e de %B de %Y, %X", date: "%d/%m/%Y", time: "%H:%M:%S", periods: ["a. m.", "p. m."],
    days: ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"],
    shortDays: ["dom", "lun", "mar", "mié", "jue", "vie", "sáb"],
    months: ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"],
    shortMonths: ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sept", "oct", "nov", "dic"],
  });
  const f = {
    rps: L.format(".4f"), dif: L.format("+.4f"), dif3: L.format("+.3f"), p: (v) => L.format(v > 0.999 && v < 1 ? ".4f" : ".3f")(v), ent: L.format(",d"),
    pct0: L.format(".0%"), pctS: L.format("+.1%"), u: L.format("+,.1f"), banca: L.format(",.0f"), dos: L.format(".2f"),
    mil: (v) => L.format("+.1f")(v * 1000),
    eje: L.format(".3f"), ejeMil: L.format("+.0f"), ejePct: L.format(".0%"), ejeInt: L.format(",.0f"),
    fecha: T.utcFormat("%-d %b %Y"), mes: T.utcFormat("%b %Y"),
  };
  const fecha = d3.utcParse("%Y-%m-%d");
  const COLOR_MODELO = {"M1 LSTM": 0, "M2 Poisson dinámico": 1, "M3 Random Forest": 2, "Fusión M1+M2+M3": 3};
  const color = (i) => dash.colors[i % dash.colors.length];

  function estado(...ids) {
    let st = "ok";
    for (const id of ids) {
      const s = dash.data(id).status;
      if (s === "error" || s === "missing") return "error";
      if (s !== "ok" && st === "ok") st = s;
    }
    return st;
  }

  const enc = (s) => String(s).replace(/%/g, "%25").replace(/&/g, "%26").replace(/=/g, "%3D");
  const donde = (o) => Object.entries(o).map(([k, v]) => `${enc(k)}=${enc(v)}`).join("&");

  // Un valor dentro de una frase o tarjeta, con su marca de origen.
  function valor(el, ids, fn) {
    const st = estado(...[].concat(ids));
    el.classList.toggle("dash-skeleton", st === "loading");
    if (st !== "ok") { el.textContent = st === "error" ? "no disponible" : "—"; return; }
    const r = fn();
    if (!r) { el.textContent = "—"; return; }
    const s = document.createElement("span");
    s.textContent = r.texto;
    if (r.source) s.dataset.source = r.source;
    if (r.field) s.dataset.field = r.field;
    if (r.where) s.dataset.where = r.where;
    if (r.row != null) s.dataset.row = String(r.row);
    if (r.clase) s.className = r.clase;
    el.replaceChildren(s);
    if (r.despues) el.append(document.createTextNode(r.despues));
  }

  function fallo(el, texto) {
    el.replaceChildren();
    const p = document.createElement("p");
    p.className = "pp-error";
    p.textContent = texto || "No se pudieron cargar los datos de este gráfico.";
    el.append(p);
  }

  // Deja el contenedor listo para dibujar; devuelve false mientras los datos no estén.
  function preparar(el, ...ids) {
    const st = estado(...ids);
    el.classList.toggle("dash-skeleton", st === "loading");
    if (st === "ok") return true;
    if (st === "error") fallo(el); else el.replaceChildren();
    return false;
  }

  function lienzo(el, alto, aria) {
    el.replaceChildren();
    const W = Math.max(260, Math.floor(el.clientWidth));
    const svg = d3.select(el).append("svg").attr("width", W).attr("height", alto).attr("role", "img").attr("aria-label", aria);
    return {svg, W, H: alto};
  }

  function anchoTexto(svg, textos, clase) {
    const g = svg.append("g").attr("class", clase || "pp-eje");
    let w = 0;
    for (const t of textos) w = Math.max(w, g.append("text").text(t).node().getComputedTextLength());
    g.remove();
    return w;
  }

  function tip(el) {
    const t = document.createElement("div");
    t.className = "pp-tip";
    t.hidden = true;
    el.append(t);
    return {
      mostrar(lineas, x, y) {
        t.replaceChildren(...lineas.filter(Boolean).map((l) => { const d = document.createElement("div"); d.textContent = l; return d; }));
        t.hidden = false;
        const w = el.clientWidth, tw = t.offsetWidth, th = t.offsetHeight;
        let izq = x + 14;
        if (izq + tw > w) izq = Math.max(0, x - tw - 14);
        let arr = y - th - 10;
        if (arr < 0) arr = y + 14;
        t.style.left = `${izq}px`;
        t.style.top = `${arr}px`;
      },
      ocultar() { t.hidden = true; },
    };
  }

  // Muestra una de cada k etiquetas para que no se pisen.
  function ralear(valores, ancho, anchoEtiqueta) {
    const caben = Math.max(1, Math.floor(ancho / (anchoEtiqueta + 14)));
    const k = Math.ceil(valores.length / caben);
    return valores.filter((_, i) => i % k === 0);
  }

  /* Líneas: series de puntos {x, y, tip}. x: "punto" (categorías), "tiempo" o "lineal". */
  function lineas(el, c) {
    const {svg, W, H} = lienzo(el, c.alto || 280, c.aria);
    const todos = c.series.flatMap((s) => s.puntos.map((p) => ({...p, serie: s})));
    if (!todos.length) { fallo(el, "Sin datos para mostrar."); return; }
    const ys = todos.map((p) => p.y).concat((c.refs || []).map((r) => r.y));
    if (c.diagonal) ys.push(...todos.map((p) => p.x));
    let [y0, y1] = d3.extent(ys);
    if (c.y.incluirCero) { y0 = Math.min(0, y0); y1 = Math.max(0, y1); }
    const pad = (y1 - y0) * 0.06 || Math.abs(y1) * 0.1 || 0.001;
    const y = d3.scaleLinear().domain([y0 - pad, y1 + pad]).nice(5);
    const ticksY = y.ticks(5);
    const m = {top: 12, right: 16, bottom: 28, left: Math.ceil(anchoTexto(svg, ticksY.map(c.y.formato))) + 12};
    let x, ejeX;
    const ancho = () => W - m.left - m.right;
    if (c.x.tipo === "tiempo") {
      x = d3.scaleUtc().domain(d3.extent(todos, (p) => p.x));
      m.right = Math.max(m.right, anchoTexto(svg, [c.x.formato(x.domain()[1])]) / 2 + 4);
      x.range([m.left, W - m.right]);
      ejeX = d3.axisBottom(x).ticks(Math.max(2, Math.floor(ancho() / 90))).tickFormat(c.x.formato);
    } else if (c.x.tipo === "lineal") {
      const xs = todos.map((p) => p.x);
      x = d3.scaleLinear().domain([Math.min(0, d3.min(xs)), d3.max(xs)]).nice();
      m.right = Math.max(m.right, anchoTexto(svg, [c.x.formato(x.domain()[1])]) / 2 + 4);
      x.range([m.left, W - m.right]);
      ejeX = d3.axisBottom(x).ticks(Math.max(2, Math.floor(ancho() / 70))).tickFormat(c.x.formato);
    } else {
      const etq = anchoTexto(svg, c.x.dominio);
      m.right = Math.max(m.right, etq / 2);
      x = d3.scalePoint().domain(c.x.dominio).range([m.left, W - m.right]).padding(0.1);
      ejeX = d3.axisBottom(x).tickValues(ralear(c.x.dominio, ancho(), etq));
    }
    y.range([H - m.bottom, m.top]);
    svg.append("g").attr("class", "pp-grid").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(ticksY).tickSize(-ancho()).tickFormat(""));
    svg.append("g").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(ticksY).tickFormat(c.y.formato)).call((g) => g.select(".domain").remove());
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(ejeX);
    for (const r of c.refs || []) {
      svg.append("line").attr("x1", m.left).attr("x2", W - m.right).attr("y1", y(r.y)).attr("y2", y(r.y))
        .style("stroke", "var(--cds-chart-reference)").attr("stroke-dasharray", "4 3");
      if (r.etiqueta) svg.append("text").attr("class", "pp-etq-suave").attr("x", W - m.right).attr("y", y(r.y) - 5)
        .attr("text-anchor", "end").text(r.etiqueta);
    }
    if (c.diagonal) {
      const [a, b] = x.domain();
      const lo = Math.max(a, y.domain()[0]), hi = Math.min(b, y.domain()[1]);
      if (hi > lo) svg.append("line").attr("x1", x(lo)).attr("y1", y(lo)).attr("x2", x(hi)).attr("y2", y(hi))
        .style("stroke", "var(--cds-chart-reference)").attr("stroke-dasharray", "4 3");
    }
    const linea = d3.line().x((p) => x(p.x)).y((p) => y(p.y));
    for (const s of c.series) {
      svg.append("path").datum(s.puntos).attr("fill", "none").style("stroke", s.color)
        .attr("stroke-width", s.ancho || 2).attr("stroke-dasharray", s.discontinua ? "5 4" : null).attr("d", linea);
      if (c.marcadores) svg.append("g").selectAll("circle").data(s.puntos).join("circle")
        .attr("cx", (p) => x(p.x)).attr("cy", (p) => y(p.y)).attr("r", 3).style("fill", s.color);
    }
    const foco = svg.append("circle").attr("r", 5).attr("fill", "none").attr("stroke-width", 2).style("display", "none");
    const t = tip(el);
    const conTip = todos.filter((p) => p.tip);
    svg.append("rect").attr("x", m.left).attr("y", m.top).attr("width", Math.max(0, ancho())).attr("height", Math.max(0, H - m.top - m.bottom))
      .attr("fill", "transparent")
      .on("pointermove", (ev) => {
        const [px, py] = d3.pointer(ev);
        const p = d3.least(conTip, (q) => (x(q.x) - px) ** 2 + (y(q.y) - py) ** 2);
        if (!p) return;
        foco.style("display", null).attr("cx", x(p.x)).attr("cy", y(p.y)).style("stroke", p.serie.color);
        t.mostrar(p.tip, x(p.x), y(p.y));
      })
      .on("pointerleave", () => { foco.style("display", "none"); t.ocultar(); });
  }

  /* Puntos por modelo: dos valores por fila (validación y prueba), unidos por una línea. */
  function puntosModelos(el, c) {
    const fila = 30;
    const {svg, W, H} = lienzo(el, c.filas.length * fila + 40, c.aria);
    const m = {top: 8, right: 18, bottom: 28, left: Math.ceil(anchoTexto(svg, c.filas.map((r) => r.modelo), "pp-etq")) + 14};
    const vals = c.filas.flatMap((r) => [r.a, r.b]).filter((v) => v != null);
    const [v0, v1] = d3.extent(vals);
    const pad = (v1 - v0) * 0.08 || 0.001;
    const x = d3.scaleLinear().domain([v0 - pad, v1 + pad]).nice().range([m.left, W - m.right]);
    const y = d3.scaleBand().domain(c.filas.map((r) => r.modelo)).range([m.top, H - m.bottom]).padding(0.4);
    const ticks = x.ticks(Math.max(2, Math.floor((W - m.left - m.right) / 80)));
    svg.append("g").attr("class", "pp-grid").attr("transform", `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).tickValues(ticks).tickSize(-(H - m.top - m.bottom)).tickFormat(""));
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`).call(d3.axisBottom(x).tickValues(ticks).tickFormat(c.formatoEje));
    const g = svg.append("g").selectAll("g").data(c.filas).join("g").attr("transform", (r) => `translate(0,${y(r.modelo) + y.bandwidth() / 2})`);
    g.append("text").attr("class", (r) => r.destacar ? "pp-etq" : "pp-etq-suave").attr("x", m.left - 10).attr("dy", "0.35em")
      .attr("text-anchor", "end").style("font-weight", (r) => r.destacar ? "600" : null).text((r) => r.modelo);
    g.append("line").attr("x1", (r) => x(r.a)).attr("x2", (r) => x(r.b)).style("stroke", "var(--cds-chart-muted)").attr("stroke-width", 2);
    g.append("circle").attr("cx", (r) => x(r.a)).attr("r", 5).style("fill", c.colores[0]);
    g.append("circle").attr("cx", (r) => x(r.b)).attr("r", 5).style("fill", c.colores[1]);
    const t = tip(el);
    g.append("rect").attr("x", m.left).attr("y", -y.step() / 2).attr("width", W - m.left - m.right).attr("height", y.step())
      .attr("fill", "transparent")
      .on("pointermove", (ev, r) => { const [px] = d3.pointer(ev, el); t.mostrar(r.tip, px, y(r.modelo)); })
      .on("pointerleave", () => t.ocultar());
  }

  /* Mapa de calor: filas × columnas, con el valor escrito en cada celda. */
  function mapaCalor(el, c) {
    const alto = c.filas.length * 34 + 60;
    const {svg, W, H} = lienzo(el, alto, c.aria);
    const izq = Math.ceil(anchoTexto(svg, c.filas, "pp-etq")) + 12;
    const anchoCol = (W - izq - 8) / c.columnas.length;
    const etq = anchoTexto(svg, c.columnas);
    const girar = etq + 8 > anchoCol;
    const arriba = girar ? Math.ceil(etq * 0.55) + 14 : 24;
    const x = d3.scaleBand().domain(c.columnas).range([izq, W - 8]).padding(0.06);
    const y = d3.scaleBand().domain(c.filas).range([arriba, H - 8]).padding(0.06);
    const max = d3.max(c.celdas, (d) => Math.abs(d.v)) || 1;
    svg.append("g").selectAll("text").data(c.columnas).join("text").attr("class", "pp-etq-suave")
      .attr("transform", (d) => girar ? `translate(${x(d) + x.bandwidth() / 2},${arriba - 6}) rotate(-35)` : `translate(${x(d) + x.bandwidth() / 2},${arriba - 8})`)
      .attr("text-anchor", girar ? "start" : "middle").text((d) => d);
    svg.append("g").selectAll("text").data(c.filas).join("text").attr("class", "pp-etq")
      .attr("x", izq - 8).attr("y", (d) => y(d) + y.bandwidth() / 2).attr("dy", "0.35em").attr("text-anchor", "end").text((d) => d);
    const t = tip(el);
    const g = svg.append("g").selectAll("g").data(c.celdas).join("g").attr("transform", (d) => `translate(${x(d.col)},${y(d.fila)})`);
    g.append("rect").attr("width", x.bandwidth()).attr("height", y.bandwidth()).attr("rx", 3)
      .style("fill", (d) => d.neutro ? "var(--cds-chart-muted)" : d.v >= 0 ? c.colorPositivo : c.colorNegativo)
      .style("fill-opacity", (d) => d.neutro ? 0.35 : 0.12 + 0.78 * Math.abs(d.v) / max)
      .style("stroke", (d) => d.marcar ? "var(--color-fg)" : null).attr("stroke-width", (d) => d.marcar ? 2 : null)
      .on("pointermove", (ev, d) => { const [px, py] = d3.pointer(ev, el); t.mostrar(d.tip, px, py); })
      .on("pointerleave", () => t.ocultar());
    g.append("text").attr("class", "pp-etq").attr("x", x.bandwidth() / 2).attr("y", y.bandwidth() / 2).attr("dy", "0.35em")
      .attr("text-anchor", "middle").style("pointer-events", "none").text((d) => d.texto);
  }

  /* Barras verticales desde una base (la banca inicial de 100), con el valor escrito. */
  function barrasBase(el, c) {
    const {svg, W, H} = lienzo(el, c.alto || 280, c.aria);
    const max = d3.max(c.filas, (d) => d.v);
    const y = d3.scaleLinear().domain([0, Math.max(max, c.base) * 1.12]).nice();
    const ticks = y.ticks(5);
    const m = {top: 18, right: 12, bottom: 28, left: Math.ceil(anchoTexto(svg, ticks.map(c.formatoEje))) + 12};
    const etq = anchoTexto(svg, c.filas.map((d) => d.etiqueta));
    const x = d3.scaleBand().domain(c.filas.map((d) => d.etiqueta)).range([m.left, W - m.right]).padding(0.25);
    y.range([H - m.bottom, m.top]);
    svg.append("g").attr("class", "pp-grid").attr("transform", `translate(${m.left},0)`)
      .call(d3.axisLeft(y).tickValues(ticks).tickSize(-(W - m.left - m.right)).tickFormat(""));
    svg.append("g").attr("transform", `translate(${m.left},0)`).call(d3.axisLeft(y).tickValues(ticks).tickFormat(c.formatoEje))
      .call((g) => g.select(".domain").remove());
    svg.append("g").attr("transform", `translate(0,${H - m.bottom})`)
      .call(d3.axisBottom(x).tickValues(ralear(x.domain(), W - m.left - m.right, etq)));
    const t = tip(el);
    svg.append("g").selectAll("rect").data(c.filas).join("rect")
      .attr("x", (d) => x(d.etiqueta)).attr("width", x.bandwidth())
      .attr("y", (d) => y(Math.max(d.v, c.base))).attr("height", (d) => Math.max(1, Math.abs(y(d.v) - y(c.base))))
      .style("fill", (d) => d.destacar ? "var(--cds-chart-status-critical)" : "var(--cds-chart-muted)")
      .on("pointermove", (ev, d) => { const [px, py] = d3.pointer(ev, el); t.mostrar(d.tip, px, py); })
      .on("pointerleave", () => t.ocultar());
    if (x.bandwidth() >= 22) svg.append("g").selectAll("text").data(c.filas).join("text").attr("class", "pp-etq")
      .attr("x", (d) => x(d.etiqueta) + x.bandwidth() / 2).attr("y", (d) => d.v >= c.base ? y(d.v) - 5 : y(d.v) + 13)
      .attr("text-anchor", "middle").style("pointer-events", "none").text((d) => c.formatoValor(d.v));
    svg.append("line").attr("x1", m.left).attr("x2", W - m.right).attr("y1", y(c.base)).attr("y2", y(c.base))
      .style("stroke", "var(--cds-chart-reference)").attr("stroke-dasharray", "4 3");
    svg.append("text").attr("class", "pp-etq-suave").attr("x", W - m.right).attr("y", y(c.base) - 5).attr("text-anchor", "end").text(c.etiquetaBase);
  }

  /* Filas de una tabla: columnas [{campo, fmt, clase, claseCelda}], clave para data-key. */
  function filasTabla(tbody, filas, columnas, clave) {
    tbody.replaceChildren(...filas.map((r) => {
      const tr = document.createElement("tr");
      if (clave) tr.dataset.key = enc(r[clave]);
      for (const c of columnas) {
        const td = document.createElement("td");
        const v = r[c.campo];
        td.textContent = v == null ? "—" : (c.fmt ? c.fmt(v, r) : String(v));
        const clases = [c.clase, c.claseCelda ? c.claseCelda(r) : null].filter(Boolean);
        if (clases.length) td.className = clases.join(" ");
        tr.append(td);
      }
      return tr;
    }));
  }

  function filaError(tbody, columnas, texto) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = columnas;
    td.className = "pp-error";
    td.textContent = texto;
    tr.append(td);
    tbody.replaceChildren(tr);
  }

  window.PP = {f, fecha, estado, donde, valor, fallo, preparar, lineas, puntosModelos, mapaCalor, barrasBase,
    filasTabla, filaError, color, COLOR_MODELO};
})();
