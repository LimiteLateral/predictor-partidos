# Predictor de partidos de fútbol

Trabajo semestral de Machine Learning y Business Intelligence (Universidad de Concepción, 2026-2). Integrantes: Maximiliano Ibáñez Bazán y Juan Pablo.

El sistema pronostica local, empate y visita en las 5 grandes ligas europeas para un **apostador informado**, compara esos pronósticos con el mercado y sugiere apuestas solo cuando la ventaja supera un umbral. La fuerza de cada equipo y la ventaja de local son **estados que evolucionan en el tiempo dentro del modelo**. Un Random Forest con variables construidas a mano corre en paralelo para medir cuánto aporta ese enfoque.

## Resultados

Prueba única 2025/26 (1.752 partidos), con modelos, hiperparámetros y umbral fijados en 2024/25. El detalle está en `reportes/resultados.md` y en el notebook 06.

| Modelo | RPS 2024/25 (validación) | RPS 2025/26 (prueba) |
| --- | --- | --- |
| Mercado: Bet365 pre-cierre con Shin | 0,1942 | 0,1976 |
| M2 Poisson dinámico (elegido para decidir) | 0,1990 | 0,2019 |
| Fusión M1+M2+M3 | 0,1991 | 0,2017 |
| Elo | 0,1994 | 0,2039 |
| Dixon–Coles con pesos | 0,2000 | 0,2027 |
| M3 Random Forest | 0,2006 | 0,2038 |
| M1 LSTM | 0,2009 | 0,2027 |
| Dixon–Coles estático | 0,2042 | 0,2054 |

- **H1, los modelos aportan:** el Poisson dinámico supera al Dixon–Coles estático (p = 0,001; 0,005 con Holm) y queda en el límite frente al Elo (p = 0,011; 0,057 con Holm). La LSTM y el bosque no superan a los controles con significancia.
- **H2, el tiempo dentro del modelo aporta:** el Poisson dinámico supera al Random Forest (p = 0,026; 0,053 con Holm); la LSTM no (p = 0,20).
- **H3, la red aporta:** no. La LSTM no supera al Poisson dinámico (p = 0,80). Con unos 9 mil partidos de entrenamiento basta una regla de actualización simple, como advierte ISLR §10.6.
- **H4, información propia:** no. En ningún modelo el coeficiente frente al precio es positivo, así que ninguno aporta información que el mercado no tenga.
- **Capa de decisión:** ningún umbral terminó con ganancia en 2024/25, así que la recomendación es **no apostar**. Como dato descriptivo, las 326 apuestas de 2025/26 con el umbral de 20% dieron un ROI de +1,7%, con un intervalo de 95% de −21,6% a +26,9%: no se distingue de cero.
- **H5 (CLV):** pendiente, porque requiere las cuotas de cierre.

El resultado es coherente con la literatura: los modelos con datos públicos no le ganan al precio de las casas (Baboota y Kaur, 2019; Yeung et al., 2024). El aporte del proyecto es medir con rigor cuánto aporta cada pieza: el tiempo dentro del modelo mejora frente a los modelos estáticos, y la red no supera a la regla estadística.


## Problema y solución

**Pregunta de negocio.** ¿Puede un modelo en que la fuerza de cada equipo y la ventaja de local evolucionan en el tiempo, con la información disponible al momento de la cuota pre-cierre, pronosticar local, empate y visita en las 5 grandes ligas con un RPS cercano al del mercado y mejor que el de un modelo estático, y elegir apuestas con valor en la temporada 2025/26?

**Solución.** Un flujo semanal: ETL → base DuckDB → modelos → capa de decisión → app Streamlit → monitoreo.

| Modelo | Rol | Cómo entra el tiempo | Notebook |
| --- | --- | --- | --- |
| M1 · LSTM con memoria por equipo | Principal | Memoria por equipo, actualizada tras cada partido y proyectada según los días sin jugar | 04 |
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
    D --> APP[App Streamlit<br/>Próxima fecha · Ficha del equipo · Desempeño · Backtest]
    V --> MON[Monitoreo<br/>RPS móvil frente al mercado, alertas]
    MON -.->|dispara el ETL de la semana siguiente| E
```

Cada fecha solo agrega una actualización de estados y una fila de variables por partido; los modelos no se reentrenan dentro de la temporada. Eso hace barato mantener el pipeline en el tiempo.

## Estructura del repositorio

```
├── notebooks/                    # pipeline, en orden (con resultados ejecutados)
│   ├── 01_datos_etl.ipynb
│   ├── 02_controles_mercado.ipynb
│   ├── 03_poisson_dinamico.ipynb
│   ├── 04_lstm_memoria.ipynb
│   ├── 05_random_forest.ipynb
│   └── 06_evaluacion_decision.ipynb
├── predictor/                    # funciones compartidas por notebooks, app y pruebas
│   ├── etl.py  cierre.py  db.py  config.py
│   ├── elo.py  dixon_coles.py  mercado.py  goles.py
│   ├── poisson_dinamico.py  lstm_memoria.py  variables.py  random_forest.py
│   └── metricas.py  evaluacion.py  decision.py
├── app/app.py                    # app Streamlit
├── data/
│   ├── raw/MANIFEST.json         # URL, fecha y huella SHA-256 de la copia cruda
│   ├── manual/                   # tabla maestra de nombres y correcciones, con fuente
│   ├── processed/                # 5 ligas limpias (csv.gz)
│   └── predictor.duckdb          # base analítica versionada
├── modelos/                      # parámetros y pesos (LSTM, Poisson, Elo, Dixon–Coles, bosque)
├── reportes/                     # tablas de ajuste, ablación, importancia y resultados
├── docs/                         # decisiones y cumplimiento de objetivos
├── tests/                        # pruebas con pytest
└── run_pipeline.py               # ejecuta los notebooks en orden
```

## Cómo ejecutar

```bash
pip install -r requirements.txt
python run_pipeline.py          # ejecuta los notebooks 01 a 06 (unos 12 minutos en una CPU de 2 núcleos)
streamlit run app/app.py        # app de demostración
pytest                          # pruebas
```

También se puede abrir cada notebook en Jupyter o VS Code y ejecutarlo en orden. El notebook 01 descarga la base cruda si no existe.

**GPU (CUDA).** El notebook 04 usa la GPU automáticamente si PyTorch detecta una tarjeta NVIDIA (`torch.cuda.is_available()`). Sin GPU, el mismo código corre en CPU: una época toma unos 2 segundos. En Google Colab: *Entorno de ejecución → Cambiar tipo de entorno → GPU*, clonar el repositorio y ejecutar `python run_pipeline.py`.

**Cuotas de cierre (opcional).** En un equipo con acceso a football-data.co.uk, ejecutar la sección 2 del notebook 01 con `DESCARGAR_CIERRE = True` y volver a correr el pipeline. Eso habilita la vara de Pinnacle de cierre y el CLV (H5).

## Datos

- **Fuente:** [Club Football Match Data](https://github.com/xgabora/Club-Football-Match-Data-2000-2025), que reúne los datos de [football-data.co.uk](https://www.football-data.co.uk/). Copia del 02/12/2026; huella en `data/raw/MANIFEST.json`.
- **Cobertura:** 34.470 partidos de Premier League, LaLiga, Serie A, Bundesliga y Ligue 1, de 2007/08 a septiembre de 2026. Entre 2014/15 y 2025/26 hay 21.589 partidos. Todas las temporadas están completas salvo la Ligue 1 2019/20, suspendida por el COVID, y no faltan tiros al arco ni cuotas.
- **Amplitud hacia atrás:** los datos muy antiguos pueden no ayudar a pronosticar, porque el fútbol cambia (por ejemplo, la ventaja de local cae con los años). Cada modelo estima sus parámetros con a lo más 5 temporadas, y cada uno elige por separado si usa 3 o 5, sin mirar la prueba. 2007/08–2013/14 solo inicializan los estados, cuya memoria efectiva es de menos de una temporada. Literatura y evidencia en [`docs/amplitud_hacia_atras.md`](docs/amplitud_hacia_atras.md).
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
| `apuestas`, `curva_banca`, `monitoreo`, `configuracion_decision` | Capa de decisión y monitoreo |

## Validación

| Período | Uso |
| --- | --- |
| 2007/08–2013/14 | Calentar los estados (Elo, Poisson, memoria de la LSTM) |
| 2014/15–2023/24 | Entrenamiento y ajuste de hiperparámetros; cada modelo usa las últimas 3 o 5 temporadas (tope de 5), según la validación |
| 2024/25 | Validación: parada temprana de la LSTM, selección del modelo y del umbral de apuesta |
| 2025/26 | Prueba única, con todo fijo |
| 2026/27 | Solo demostración en la app |

Cada pronóstico usa solo resultados de ventanas de decisión anteriores (viernes para los partidos de viernes a lunes, martes para los de martes a jueves). Las métricas son el RPS (principal) y el log-loss; las comparaciones usan la prueba de Diebold–Mariano con corrección de Holm.

## Usuarios y riesgos

| Usuario | Qué decide | Qué usa |
| --- | --- | --- |
| Apostador informado (principal) | Si apostar, a qué resultado y cuánto | Próxima fecha |
| Servicio de pronósticos | Qué partidos publicar y con qué confianza | Desempeño |
| Analista o periodista deportivo | Cómo cambia la fuerza de un equipo | Ficha del equipo |

| Riesgo | Mitigación |
| --- | --- |
| Fuga de información (usar el resultado del mismo partido o de la misma ventana) | Ventanas de decisión; pronóstico antes de actualizar; prueba automática `test_variables_sin_fuga` |
| Cambios en la base de origen | Copia cruda con fecha y huella SHA-256; tabla procesada versionada |
| Nombres de clubes inconsistentes y partidos faltantes | Tabla maestra y correcciones con fuente; validación de conteos |
| Sobreajuste del backtest | Hiperparámetros, modelo y umbral fijados antes de 2025/26; prueba única |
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

El detalle de cada decisión, con alternativas y fuentes, está en [`docs/decisiones.md`](docs/decisiones.md). El cumplimiento de los objetivos del enunciado está en [`docs/cumplimiento_objetivos.md`](docs/cumplimiento_objetivos.md).

## Limitaciones

- **Sin cuotas de cierre en la base:** la vara de mercado es Bet365 pre-cierre y el CLV (H5) queda pendiente hasta descargar los CSV originales de football-data.
- **Sin xG:** Understat no permite descarga automática; se usan los tiros al arco como señal (plan B del planteamiento).
- **Sin valor de mercado:** los ascendidos parten de un valor estimado común, sin el ajuste por valor de Transfermarkt.
- **Descanso:** solo cuenta partidos de liga, no copas.
- **Prueba en vivo 2026/27:** para que sea válida, cada pronóstico debe registrarse con un commit antes de su fecha.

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
- Yeung, C., Bunker, R., Umemoto, R. y Fujii, K. (2024). Evaluating soccer match prediction models: a deep learning approach and feature optimization for gradient-boosted trees. *Machine Learning*, 113, 7541–7564.
- Rodríguez Cartes, S. y Caro, J. C. (2026). Clases 4 a 9 y 11, Machine Learning y Business Intelligence, Universidad de Concepción.
