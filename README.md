# Predictor de partidos de fútbol

Trabajo semestral de Machine Learning y Business Intelligence (Universidad de Concepción, 2026-2). Integrantes: Maximiliano Ibáñez Bazán y Juan Pablo Bahamonde Cepeda.

El sistema pronostica local, empate y visita en las 5 grandes ligas europeas para un **apostador informado**, compara esos pronósticos con el mercado y sugiere apuestas solo cuando la ventaja supera un umbral. La fuerza de cada equipo y la ventaja de local son **estados que evolucionan en el tiempo dentro del modelo**. Un Random Forest con variables construidas a mano corre en paralelo para medir cuánto aporta ese enfoque.

La **plataforma para el usuario** es la página *Próximos partidos* de la app: partidos por jugar con cuotas, probabilidades, riesgo y recomendación (ver "Plataforma: próximos partidos"). Los resultados se exploran en la página *Tablero de BI* de la misma app (ver "Tablero de BI").

## Resultados

Prueba única 2025/26 (1.752 partidos), con modelos, hiperparámetros y umbral fijados antes de mirarla. El detalle está en `reportes/resultados.md` y en el notebook 06.

| Modelo | RPS 2024/25 (validación) | RPS 2025/26 (prueba) | Cambio en la prueba frente a la v1.0 |
| --- | --- | --- | --- |
| Mercado: Bet365 pre-cierre con Shin | 0,1942 | 0,1976 | — |
| Fusión M1+M2+M3 | 0,1980 | 0,2015 | −0,0002 |
| M1 LSTM, ensamble de 5 redes (elegido para decidir) | 0,1977 | 0,2017 | −0,0010 |
| M2 Poisson dinámico | 0,1990 | 0,2018 | sin cambio |
| Dixon–Coles con pesos | 0,2000 | 0,2027 | — |
| M3 Random Forest | 0,1997 | 0,2032 | −0,0005 |
| Elo | 0,1994 | 0,2039 | — |
| Dixon–Coles estático | 0,2042 | 0,2054 | — |

- **H1, los modelos aportan:** el Poisson dinámico supera al Dixon–Coles estático (p = 0,001; 0,005 con Holm) y al Elo (p = 0,011; 0,046 con Holm). La LSTM supera al Dixon–Coles estático (p = 0,009; 0,044 con Holm) y queda en el límite frente al Elo (p = 0,022; 0,066 con Holm). El bosque no supera a los controles con significancia.
- **H2, el tiempo dentro del modelo aporta:** solo como tendencia. La LSTM y el Poisson dinámico tienen menor RPS que el bosque (p = 0,063 y 0,068; 0,126 con Holm). Con 10 temporadas el bosque mejoró y la distancia se achicó (en la v1.0, el Poisson dinámico lo superaba con p = 0,026).
- **H3, la red aporta:** no con significancia. Con más historia y un ensamble, la LSTM pasa al Poisson dinámico por 0,00015 de RPS en la prueba (p = 0,43): empatan, cuando en la v1.0 la red perdía.
- **H4, información propia:** no. En ningún modelo el coeficiente frente al precio es positivo, así que ninguno aporta información que el mercado no tenga.
- **Capa de decisión:** con la LSTM como modelo de decisión (la mejor en 2024/25), el umbral de 20% terminó la validación con una ganancia pequeña (ROI +1,5% en 370 apuestas), y la regla de la v1.0 indicó apostar. En la prueba, esas 310 apuestas perdieron 18,1% (IC 95%: −37,1% a +2,1%) y la banca con un cuarto de Kelly cayó de 100 a 42. En la v1.2 se adoptó una regla con respaldo teórico: se apuesta solo si el modelo pronostica mejor que el mercado (la condición de Kelly) y si la ganancia de validación pasa el Reality Check de White. Con esa regla, la recomendación es **no apostar**.
- **Regla de apuesta (v1.2):** en un backtest de 2016/17 a 2024/25, la regla anterior apostó en 2 temporadas y perdió 225 unidades (ROI −19%); la nueva no apostó nunca. Ningún modelo pronosticó mejor que el mercado en ninguna temporada, y apostar siempre con el umbral elegido habría perdido en 8 de 9. Detalle y teoría: [`docs/regla_apuesta.md`](docs/regla_apuesta.md).
- **H5 (CLV):** pendiente, porque requiere las cuotas de cierre.

El resultado es coherente con la literatura: los modelos con datos públicos no le ganan al precio de las casas (Baboota y Kaur, 2019; Yeung et al., 2024). El aporte del proyecto es medir con rigor cuánto aporta cada pieza: el tiempo dentro del modelo mejora frente a los modelos estáticos; con más historia y un ensamble, la red alcanza a la regla estadística; y ningún modelo supera al mercado.

### v1.1: más años de historia y mejoras de la literatura

Cada modelo se evaluó con origen móvil en 2022/23, 2023/24 y 2024/25, con ventanas de 3, 5, 7 y 10 temporadas y una de 10 ponderada por antigüedad, más cinco mejoras tomadas de la literatura. Una regla declarada antes de ver los resultados decidió qué entra: la alternativa debe bajar la pérdida media, ganar en al menos 2 de 3 orígenes y superar una prueba de ruido. La prueba 2025/26 no participó.

| Modelo | v1.0 | v1.1 | Mejora media en los 3 orígenes |
| --- | --- | --- | --- |
| M2 Poisson dinámico | 5 temporadas | 5 temporadas (nada cumple la regla) | — |
| M1 LSTM | 5 temporadas, 1 red | 10 temporadas ponderadas (vida media 3) y ensamble de 5 redes | −0,0029 y −0,0022 de NLL |
| M3 Random Forest | 3 temporadas | 10 temporadas | −0,0038 de log-loss |

- **¿Agregar años es sobreajuste? No.** La brecha entre entrenamiento y validación, descontada la dificultad de cada temporada con el mercado, no crece con la ventana en el bosque y baja en la red y en el Poisson dinámico (notebook 07). Más datos bajan la varianza; la deriva del fútbol (la ventaja de local cae con los años) existe pero es lenta.
- **Mejoras descartadas por la regla:** puntuación escalada por Fisher y ganancia de inicio de temporada en M2; descomposición ordinal y pi-ratings en el bosque. Los pi-ratings son un buen ejemplo: con una sola temporada de validación (2024/25) habrían parecido una mejora.
- **Las mejoras se confirman en la prueba,** que no se usó para elegirlas: la red baja su RPS de 2025/26 en 0,0010 y el bosque en 0,0005.
- Revisión de literatura: [`docs/literatura_mejoras.md`](docs/literatura_mejoras.md). Estudio y evidencia: [`docs/amplitud_hacia_atras.md`](docs/amplitud_hacia_atras.md).


## Problema y solución

**Pregunta de negocio.** ¿Puede un modelo en que la fuerza de cada equipo y la ventaja de local evolucionan en el tiempo, con la información disponible al momento de la cuota pre-cierre, pronosticar local, empate y visita en las 5 grandes ligas con un RPS cercano al del mercado y mejor que el de un modelo estático, y elegir apuestas con valor en la temporada 2025/26?

**Solución.** Un flujo semanal: ETL → base DuckDB → modelos → capa de decisión → app Streamlit → monitoreo.

| Modelo | Rol | Cómo entra el tiempo | Notebook |
| --- | --- | --- | --- |
| M1 · LSTM con memoria por equipo (ensamble de 5 redes) | Principal | Memoria por equipo, actualizada tras cada partido y proyectada según los días sin jugar | 04 |
| M2 · Poisson dinámico score-driven | Referencia estadística | Estados de ataque, defensa y ventaja local | 03 |
| M3 · Random Forest con extracción de características | Paralelo | Variables que resumen el pasado (forma, tabla, Elo) | 05 |
| Elo propio, Dixon–Coles estático y con pesos | Controles | Rating dinámico / sin tiempo / pesos exponenciales | 02 |
| Mercado: Bet365 pre-cierre con el método de Shin | Vara a superar | Precio al momento de decidir | 02 |

## Arquitectura BI/BA

```mermaid
flowchart TD
    A[football-data.co.uk vía xgabora<br/>resultados, tiros, cuotas Bet365 y máxima] --> E
    B[football-data.co.uk CSV originales<br/>cuotas de cierre, opcional] -.-> E
    C[Correcciones manuales<br/>nombres y partido faltante] --> E
    E[Notebook 01 · ETL<br/>regla de temporada, ventanas de decisión, validación] --> D[(DuckDB<br/>partidos · cuotas · equipos · estados · variables · pronosticos · apuestas)]
    D --> M1[04 · M1 LSTM con memoria<br/>PyTorch, CUDA si hay GPU]
    D --> M2[03 · M2 Poisson dinámico<br/>numba]
    D --> M3[05 · M3 Random Forest<br/>scikit-learn, CPU]
    D --> K[02 · Controles y mercado<br/>Elo, Dixon–Coles, Shin]
    M1 --> D
    M2 --> D
    M3 --> D
    K --> D
    D --> V[06 · Evaluación y capa de decisión<br/>RPS, Diebold–Mariano, inclusión, Kelly]
    V --> D
    D --> AN[07 · Anexo: amplitud y sobreajuste<br/>origen móvil, brecha ajustada, deriva]
    D --> APP[App Streamlit<br/>Próximos partidos · Tablero de BI · Ficha del equipo · Desempeño · Backtest]
    FD[football-data.co.uk<br/>calendario con cuotas y resultados nuevos] -.->|Actualizar, sin reentrenar| APP
    D --> TB[08 · Datos del tablero de BI<br/>14 tablas JSON con su código]
    TB --> APP
    V --> MON[Monitoreo<br/>RPS móvil frente al mercado, alertas]
    MON -.->|dispara el ETL de la semana siguiente| E
```

Cada fecha solo agrega una actualización de estados y una fila de variables por partido; los modelos no se reentrenan dentro de la temporada. Eso hace barato mantener el pipeline en el tiempo.

## Plataforma: próximos partidos

Prototipo funcional para el apostador (`streamlit run app/app.py`, página *Próximos partidos*; lógica en `predictor/proximos.py`, notebook 09). Para cada partido por jugar muestra:

| Elemento | Cómo se obtiene |
| --- | --- |
| Partidos y cuotas | `fixtures.csv` de football-data.co.uk (cuotas de Bet365 del momento), descargado con el botón *Actualizar desde internet* |
| Probabilidades L/E/V | M1 LSTM, el mejor modelo según la validación 2024/25 |
| Apuesta candidata y ventaja | El resultado con mayor ventaja = p × cuota − 1 |
| Riesgo de 1 a 10 | ⌈10 × probabilidad de perder⌉, con la menor probabilidad de ganar que dan M1, M2, M3 y el mercado (criterio maxmin; Gilboa y Schmeidler, 1989) |
| Recomendación y monto | Apostar si la ventaja supera el umbral elegido en la validación (20%); un cuarto de Kelly con tope de 2% de la banca |

Al actualizar, la app agrega los resultados nuevos de la temporada y actualiza los estados de M1, M2 y M3 **sin reentrenar**, como el resto del pipeline; los partidos por jugar forman una sola ventana final, así que cada pronóstico usa solo lo que se sabe hoy. Sin conexión se pueden subir los CSV a mano o usar la demostración (la fecha del 28 al 31 de agosto de 2026 como si fuera futura).

**Validación.** (1) Con una fecha de la base como si fuera futura, la plataforma reproduce exactamente los pronósticos del pipeline (diferencia máxima 0 en M1 y M2, 10⁻¹⁶ en M3). (2) Con los pronósticos fuera de muestra de 2015/16–2024/25, la pérdida real de la apuesta candidata sube con el índice (de 24% en los niveles 2 y 3 a 93% en el 10) y coincide con la probabilidad pesimista en cada nivel, mientras que M1 solo la subestima en 4 a 7 puntos. Detalle en el notebook 09.

**Supuesto de la recomendación.** Se recomienda apostar como si el modelo distinguiera las apuestas con valor, que es lo que pidió el equipo para el prototipo. La evidencia no lo respalda: la regla validada (R1) indica no apostar, y la app tiene un interruptor para aplicarla. Las apuestas que recomienda el umbral son, en 4 de cada 5 casos, de riesgo 8 a 10.

## Tablero de BI

El tablero es la representación final de la respuesta al problema que pide el enunciado. Es la página *Tablero de BI* de la app (`streamlit run app/app.py`), con cinco pestañas:

| Pestaña | Pregunta que responde | Contenido |
| --- | --- | --- |
| Resumen | ¿Qué modelo pronostica mejor y conviene apostar? | Indicadores clave y RPS de cada modelo en validación y prueba |
| Modelos | ¿La desventaja frente al mercado es estable? ¿Qué hipótesis se cumplen? | Distancia con el mercado por temporada y por liga, pruebas H1 a H4, ventana de historia |
| Apuestas | ¿Cuándo apostar y qué habría pasado? | Condiciones de la regla R1, backtest 2016/17–2024/25, ventaja estimada frente a realizada, banca de 2025/26 |
| Monitoreo | ¿El modelo se está alejando del mercado? | RPS móvil de 300 partidos con alerta y temporada en curso 2026/27 |
| Partidos | ¿Qué dice el modelo de un partido o equipo? | Probabilidades del modelo y del mercado, resultado y sugerencia, con filtros |

Los datos salen de `predictor/tablero.py`, que el notebook 08 ejecuta: escribe 14 archivos JSON en `reportes/tablero/`, cada uno con el código que lo generó y su tabla de origen. Cada sección del tablero tiene un desplegable *Origen de los datos* que muestra ese código, así que cada cifra se puede rastrear hasta la base. El código de la página está en `app/tablero_bi.py` y solo lee esos archivos: para actualizar el tablero se vuelve a ejecutar el notebook 08.

## Estructura del repositorio

```
├── notebooks/                    # pipeline, en orden (con resultados ejecutados)
│   ├── 01_datos_etl.ipynb
│   ├── 02_controles_mercado.ipynb
│   ├── 03_poisson_dinamico.ipynb
│   ├── 04_lstm_memoria.ipynb
│   ├── 05_random_forest.ipynb
│   ├── 06_evaluacion_decision.ipynb
│   ├── 07_amplitud_sobreajuste.ipynb   # anexo: más años y sobreajuste
│   ├── 08_tablero_bi.ipynb       # exporta los datos del tablero de BI
│   └── 09_plataforma.ipynb       # plataforma de próximos partidos: validación y demostración
├── predictor/                    # funciones compartidas por notebooks, app y pruebas
│   ├── etl.py  cierre.py  db.py  config.py
│   ├── elo.py  pi_ratings.py  dixon_coles.py  mercado.py  goles.py
│   ├── poisson_dinamico.py  lstm_memoria.py  variables.py  random_forest.py
│   ├── amplitud.py               # estudio de origen móvil y regla de decisión (v1.1)
│   ├── regla_apuesta.py          # regla de apuesta con respaldo teórico y su backtest (v1.2)
│   ├── tablero.py                # tablas del tablero de BI (v1.3)
│   ├── proximos.py               # plataforma: datos en vivo, pronósticos sin reentrenar, riesgo y recomendación (v1.4)
│   └── metricas.py  evaluacion.py  decision.py
├── app/
│   ├── app.py                    # app Streamlit: Próximos partidos, Tablero de BI, Ficha del equipo, Desempeño, Backtest
│   └── tablero_bi.py             # página Tablero de BI: lee reportes/tablero/ (v1.5)
├── data/
│   ├── raw/MANIFEST.json         # URL, fecha y huella SHA-256 de la copia cruda
│   ├── manual/                   # tabla maestra de nombres y correcciones, con fuente
│   ├── processed/                # 5 ligas limpias (csv.gz)
│   └── predictor.duckdb          # base analítica versionada
├── modelos/                      # parámetros y pesos (LSTM, Poisson, Elo, Dixon–Coles, bosque)
├── reportes/                     # tablas de ajuste, ablación, importancia y resultados; tablero/ con los datos del tablero
├── docs/                         # decisiones, literatura, amplitud, regla de apuesta y cumplimiento de objetivos
├── tests/                        # pruebas con pytest
└── run_pipeline.py               # ejecuta los notebooks en orden
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python run_pipeline.py          # ejecuta los notebooks 01 a 09 (unos 20 minutos en una CPU de 2 núcleos, reutilizando los estudios guardados)
streamlit run app/app.py        # app y tablero de BI; en Próximos partidos, "Actualizar desde internet" trae el calendario con cuotas
pytest                          # pruebas
```

También se puede abrir cada notebook en Jupyter o VS Code y ejecutarlo en orden. El notebook 01 descarga la base cruda si no existe. Los estudios de origen móvil (notebooks 03 a 05) y los pronósticos fuera de muestra de la capa de decisión (notebook 06) guardan sus resultados en la base y los reutilizan mientras su configuración no cambie; con `RECALCULAR = True` se repiten (en CPU, unos 25 minutos más el estudio de la LSTM y unos 17 los pronósticos fuera de muestra).

**GPU (CUDA).** El notebook 04 usa la GPU automáticamente si PyTorch detecta una tarjeta NVIDIA (`torch.cuda.is_available()`). Sin GPU, el mismo código corre en CPU: una época toma unos 2 segundos. En Google Colab: *Entorno de ejecución → Cambiar tipo de entorno → GPU*, clonar el repositorio y ejecutar `python run_pipeline.py`.

**Cuotas de cierre (opcional).** En un equipo con acceso a football-data.co.uk, ejecutar la sección 2 del notebook 01 con `DESCARGAR_CIERRE = True` y volver a correr el pipeline. Eso habilita la vara de Pinnacle de cierre y el CLV (H5).

## Datos

- **Fuente:** [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data-2000-2025), que reúne los datos de [football-data.co.uk](https://www.football-data.co.uk/). Copia del 02/12/2026; huella en `data/raw/MANIFEST.json`.
- **Cobertura:** 34.470 partidos de Premier League, LaLiga, Serie A, Bundesliga y Ligue 1, de 2007/08 a septiembre de 2026. Entre 2014/15 y 2025/26 hay 21.589 partidos. Todas las temporadas están completas salvo la Ligue 1 2019/20, suspendida por el COVID, y no faltan tiros al arco ni cuotas.
- **Amplitud hacia atrás:** los datos muy antiguos pueden no ayudar a pronosticar, porque el fútbol cambia (por ejemplo, la ventaja de local cae con los años). Cada modelo elige con cuántas temporadas estima sus parámetros con un estudio de origen móvil y una regla declarada de antemano: M2 usa 5, la LSTM 10 ponderadas por antigüedad y el bosque 10. 2007/08 y 2008/09 solo calientan los estados, cuya memoria efectiva es de menos de una temporada. Literatura y evidencia en [`docs/amplitud_hacia_atras.md`](docs/amplitud_hacia_atras.md).
- **Variables usadas:** fecha, equipos, goles, tiros al arco, cuota pre-cierre de Bet365 y cuota máxima.
- **Base DuckDB (`data/predictor.duckdb`):**

| Tabla | Contenido |
| --- | --- |
| `partidos` | Un partido por fila: liga, temporada, ventana de decisión, equipos, goles, tiros, marca de ascendido |
| `cuotas` | Bet365 pre-cierre y máxima (y cierre si se descargan los CSV originales) |
| `equipos` | Tabla maestra de equipos |
| `control_calidad` | Partidos esperados frente a observados por liga y temporada |
| `estados` / `estados_elo` | Ataque, defensa y ventaja local del Poisson dinámico; Elo antes de cada partido |
| `variables` | Variables del Random Forest por partido |
| `pronosticos` | Probabilidades de cada modelo por partido |
| `metricas`, `pruebas_hipotesis`, `prueba_inclusion` | Evaluación |
| `estudio_*` | Estudios de origen móvil de cada modelo: resumen por origen y pérdida por partido; `estudio_*_oos` son los pronósticos fuera de muestra 2015/16–2024/25 |
| `backtest_regla` | Backtest de las reglas de apuesta por temporada y procedimiento |
| `apuestas`, `curva_banca`, `monitoreo`, `configuracion_decision` | Capa de decisión y monitoreo |

## Validación

| Período | Uso |
| --- | --- |
| 2007/08–2013/14 | Calentar los estados (Elo, Poisson, memoria de la LSTM); desde 2009/10 pueden entrar en las ventanas largas del estudio de origen móvil |
| 2014/15–2023/24 | Entrenamiento y ajuste de hiperparámetros. La amplitud y las mejoras de la literatura se eligen con origen móvil: se pronostican 2022/23, 2023/24 y 2024/25, cada una solo con datos previos |
| 2024/25 | Validación: parada temprana de la LSTM, selección del modelo y del umbral de apuesta |
| 2025/26 | Prueba única, con todo fijo |
| 2026/27 | Solo demostración en la app |

Cada pronóstico usa solo resultados de ventanas de decisión anteriores (viernes para los partidos de viernes a lunes, martes para los de martes a jueves). Las métricas son el RPS (principal) y el log-loss; las comparaciones usan la prueba de Diebold–Mariano con corrección de Holm.

## Usuarios y riesgos

| Usuario | Qué decide | Qué usa |
| --- | --- | --- |
| Apostador informado (principal) | Si apostar, a qué resultado y cuánto | Próximos partidos |
| Servicio de pronósticos | Qué partidos publicar y con qué confianza | Desempeño y Tablero de BI |
| Analista o periodista deportivo | Cómo cambia la fuerza de un equipo | Ficha del equipo |

| Riesgo | Mitigación |
| --- | --- |
| Fuga de información (usar el resultado del mismo partido o de la misma ventana) | Ventanas de decisión; pronóstico antes de actualizar; prueba automática `test_variables_sin_fuga` |
| Cambios en la base de origen | Copia cruda con fecha y huella SHA-256; tabla procesada versionada |
| Nombres de clubes inconsistentes y partidos faltantes | Tabla maestra y correcciones con fuente; validación de conteos |
| Sobreajuste del backtest | Hiperparámetros, modelo y umbral fijados antes de 2025/26; prueba única |
| Sobreajuste en la selección (elegir mirando una sola temporada) | Origen móvil con tres temporadas, regla declarada de antemano, varias semillas para la LSTM. El umbral de apuesta se elige con una sola temporada, pero desde la v1.2 solo se apuesta si su ganancia pasa el Reality Check de White y el modelo pronostica mejor que el mercado |
| Cambios de régimen (COVID, reglas) | Ventaja local dinámica; monitoreo con alerta |
| Apuesta problemática | "No apostar" por defecto, un cuarto de Kelly con tope de 2%, aviso de juego responsable |
| Marco legal en Chile | Herramienta de apoyo analítico, sin intermediar apuestas |

## Historial de versiones

| Versión | Fecha | Cambios y decisiones |
| --- | --- | --- |
| v0.1 | 08/10/2026 | Avance: ETL v1 (regla de temporada, tabla maestra, partido faltante, Ligue 1 truncada), Elo provisional detectado, modelos propuestos: Dixon–Coles, logit multinomial, Random Forest y LightGBM |
| v0.2 | 22/10/2026 | Planteamiento revisado tras la observación docente: el tiempo entra dentro del modelo (estados dinámicos); decisión con cuota pre-cierre; vara de mercado con Shin; RPS con Diebold–Mariano; ROI solo descriptivo |
| v0.3 | 25/11/2026 | La LSTM con memoria por equipo pasa a ser el modelo principal (sugerencia del profesor); el Poisson dinámico queda como referencia |
| v0.4 | 26/11/2026 | Se suma el Random Forest con extracción de características en paralelo y el entrenamiento de la LSTM con CUDA |
| v1.0 | 02/12/2026 | Implementación completa: notebooks 01–06, base DuckDB, app Streamlit, pruebas. Calentamiento desde 2007/08 y amplitud hacia atrás elegida por validación. Decisiones de implementación D6, D7 y D12–D17 en `docs/decisiones.md` |
| v1.1 | 02/12/2026 | Revisión de literatura dentro y fuera del fútbol; estudio de origen móvil con 3 a 10 temporadas y regla declarada de antemano; la LSTM pasa a 10 temporadas ponderadas y ensamble de 5 redes, el bosque a 10 temporadas; se prueban y descartan cinco mejoras; anexo de sobreajuste (notebook 07). Decisiones D18–D20 |
| v1.2 | 02/12/2026 | Regla de apuesta con respaldo teórico (condición de Kelly y Reality Check de White), probada con un backtest de 2016/17 a 2024/25 con pronósticos fuera de muestra; se adopta porque la anterior perdió 225 unidades y la nueva no apuesta. Decisión D21 |
| v1.3 | 02/12/2026 | Tablero de BI con 5 pestañas (Resumen, Modelos, Apuestas, Monitoreo y Partidos), alimentado por 14 tablas que exporta el notebook 08 con su código de origen. Decisión D22 |
| v1.4 | 02/12/2026 | Plataforma de próximos partidos en la app: calendario y resultados nuevos de football-data, pronósticos sin reentrenar, índice de riesgo de 1 a 10 validado fuera de muestra y recomendación con monto (notebook 09). Decisión D23 |
| v1.5 | 02/12/2026 | El tablero de BI pasa a ser una página de la app Streamlit (`app/tablero_bi.py`) que lee los mismos 14 archivos del notebook 08: todo corre desde el repositorio. Pruebas automáticas que cargan cada archivo del tablero y ejecutan cada página de la app. Decisión D24 |

El detalle de cada decisión, con alternativas y fuentes, está en [`docs/decisiones.md`](docs/decisiones.md). El cumplimiento de los objetivos del enunciado está en [`docs/cumplimiento_objetivos.md`](docs/cumplimiento_objetivos.md).

## Limitaciones

- **Sin cuotas de cierre en la base:** la vara de mercado es Bet365 pre-cierre y el CLV (H5) queda pendiente hasta descargar los CSV originales de football-data.
- **Sin xG:** Understat no permite descarga automática; se usan los tiros al arco como señal (plan B del planteamiento).
- **Sin valor de mercado:** los ascendidos parten de un valor estimado común, sin el ajuste por valor de Transfermarkt.
- **Descanso:** solo cuenta partidos de liga, no copas.
- **Prueba en vivo 2026/27:** para que sea válida, cada pronóstico debe registrarse con un commit antes de su fecha.
- **Regla de apuesta de la v1.2:** se diseñó después de ver la prueba 2025/26, así que esa temporada ya no sirve para evaluarla; su respaldo es la teoría y el backtest 2016/17–2024/25, y su prueba limpia será la temporada en vivo 2026/27.
- **Hiperparámetros del bosque:** se buscaron con ventanas de 5 temporadas y no se volvieron a buscar con 10.
- **Tablero de BI:** lee copias fijas de los resultados, no la base en vivo; se actualiza al volver a ejecutar el notebook 08 y reemplazar los archivos.
- **Plataforma:** depende de que football-data.co.uk publique el calendario (cuotas del fin de semana los viernes y de mitad de semana los martes, en la tarde del Reino Unido); entre medio puede no haber partidos por jugar. football-data no indica la zona horaria de la hora de inicio. Un equipo que la base nunca vio parte como un ascendido.

## Referencias

- Baboota, R. y Kaur, H. (2019). Predictive analysis and modelling football results using machine learning approach for English Premier League. *International Journal of Forecasting*, 35(2), 741–755.
- Berrar, D., Lopes, P. y Dubitzky, W. (2019). Incorporating domain knowledge in machine learning for soccer outcome prediction. *Machine Learning*, 108, 97–126.
- Bunker, R., Yeung, C. y Fujii, K. (2024). Machine learning for soccer match result prediction. arXiv:2403.07669.
- Constantinou, A. C. y Fenton, N. E. (2012). Solving the problem of inadequate scoring rules for assessing probabilistic football forecast models. *Journal of Quantitative Analysis in Sports*, 8(1).
- Diebold, F. X. y Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics*, 13(3), 253–263.
- Dixon, M. J. y Coles, S. G. (1997). Modelling association football scores and inefficiencies in the football betting market. *JRSS Series C*, 46, 265–280.
- Fair, R. C. y Shiller, R. J. (1990). Comparing information in forecasts from econometric models. *American Economic Review*, 80(3), 375–389.
- Hubáček, O., Šourek, G. y Železný, F. (2019b). Learning to predict soccer results from relational data with gradient boosted trees. *Machine Learning*, 108(1), 29–47.
- Hvattum, L. M. y Arntzen, H. (2010). Using ELO ratings for match result prediction in association football. *International Journal of Forecasting*, 26(3), 460–470.
- James, G., Witten, D., Hastie, T. y Tibshirani, R. (2021). *An Introduction to Statistical Learning* (2.ª ed.). Springer. §8.2 y §10.5–10.6.
- Koopman, S. J. y Lit, R. (2019). Forecasting football match results in national league competitions using score-driven time series models. *International Journal of Forecasting*, 35(2), 797–809.
- Kumar, S., Zhang, X. y Leskovec, J. (2019). Predicting dynamic embedding trajectory in temporal interaction networks. KDD 2019.
- Mead, J., O'Hare, A. y McMenemy, P. (2023). Expected goals in football: improving model performance and demonstrating value. *PLOS ONE*, 18(4), e0282295.
- Niculescu-Mizil, A. y Caruana, R. (2005). Predicting good probabilities with supervised learning. ICML 2005.
- Rossi, E. et al. (2020). Temporal graph networks for deep learning on dynamic graphs. arXiv:2006.10637.
- Shin, H. S. (1993). Measuring the incidence of insider trading in a market for state-contingent claims. *The Economic Journal*, 103(420), 1141–1153.
- Štrumbelj, E. (2014). On determining probability forecasts from betting odds. *International Journal of Forecasting*, 30(4), 934–943.
- Wheatcroft, E. (2021). Evaluating probabilistic forecasts of football matches: the case against the ranked probability score. *Journal of Quantitative Analysis in Sports*.
- Wooldridge, J. M. (2016). *Introductory Econometrics: A Modern Approach* (6.ª ed.). Cengage.
- Referencias de la v1.1 (deriva de concepto, origen móvil, sobreajuste en la selección, modelos score-driven, Glicko, ensambles profundos, GRU-D, clasificación ordinal, pi-ratings, combinación de pronósticos): ver [`docs/literatura_mejoras.md`](docs/literatura_mejoras.md).
- Referencias de la v1.2 (Kelly, Cover y Thomas, maldición del optimizador, Reality Check de White, Kelly con incertidumbre, eficiencia de los mercados de fútbol): ver [`docs/regla_apuesta.md`](docs/regla_apuesta.md).
- Yeung, C., Bunker, R., Umemoto, R. y Fujii, K. (2024). Evaluating soccer match prediction models: a deep learning approach and feature optimization for gradient-boosted trees. *Machine Learning*, 113, 7541–7564.
- Rodríguez Cartes, S. y Caro, J. C. (2026). Clases 4 a 9 y 11, Machine Learning y Business Intelligence, Universidad de Concepción.
