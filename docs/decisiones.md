# Registro de decisiones técnicas y metodológicas

Cada decisión puede abrirse como un *issue* de GitHub (título = encabezado, cuerpo = el texto), como sugiere el enunciado del trabajo. Las fechas corresponden a cuándo se tomó la decisión.

## D1 · El tiempo entra dentro del modelo, no como columna (22/10/2026)
- **Contexto:** observación docente tras el avance del 08/10: los modelos eran inconsistentes con la pregunta, porque el tiempo entraba como variables rezagadas.
- **Decisión:** la fuerza de cada equipo y la ventaja de local son estados que se actualizan tras cada partido (M1 LSTM con memoria y M2 Poisson dinámico).
- **Alternativas descartadas:** logit multinomial y LightGBM con variables rezagadas.
- **Fuentes:** Koopman y Lit (2019); Wooldridge (2016, §10-1, §11-3).

## D2 · LSTM con memoria por equipo como modelo principal (25/11/2026)
- **Contexto:** sugerencia del profesor de usar LSTM o redes recurrentes.
- **Decisión:** memoria (h, c) por equipo al estilo JODIE/TGN, proyectada por días sin jugar; cabeza que entrega λ local y λ visita.
- **Por qué no una LSTM sobre ventanas fijas:** la memoria por equipo procesa toda la historia y no exige elegir el largo de la ventana. Queda como plan B; no fue necesario.
- **Fuentes:** Kumar et al. (2019); Rossi et al. (2020); ISLR §10.5.

## D3 · Poisson dinámico como referencia estadística (25/11/2026)
- **Decisión:** se mantiene el modelo score-driven, con 8 hiperparámetros estimados por verosimilitud un paso adelante.
- **Por qué:** con unos 18 mil partidos de entrenamiento, una red no tiene garantía de superar a un modelo simple (ISLR §10.6; Yeung et al., 2024). Si la LSTM no lo supera, ese también es un resultado.

## D4 · Random Forest con extracción de características en paralelo (26/11/2026)
- **Contexto:** recomendación del profesor.
- **Decisión:** M3 resume el pasado en variables (último partido, últimos 5, últimos 6 meses, tabla, Elo, descanso). Sirve como comparación: la hipótesis H2 mide si llevar el tiempo dentro del modelo mejora frente a buenos resúmenes.
- **Ajustes a la lista original:** sale "último mes" (repite los últimos 5) y los resultados individuales 2 a 5; "promedio de victorias" se mantiene en 6 meses y se suma el % de empates; se agregan Elo, rivales recientes, descanso y diferencias. No entran H2H, "sin público" ni cuotas.
- **Fuentes:** clase 5 (Random Forest, `max_features`, `min_samples_leaf`); Berrar et al. (2019); Hubáček et al. (2019b); Bunker et al. (2024).

## D5 · Regla de temporada con corte especial en 2020 (08/10/2026, ETL v1)
- **Decisión:** temporada = año de inicio, con corte el 1 de julio; en 2020 el corte es el 10 de agosto.
- **Por qué:** la base no trae temporada y 2019/20 terminó en julio y agosto de 2020.

## D6 · Tabla maestra de nombres (02/12/2026)
- **Decisión:** `data/manual/nombres_equipos.csv` unifica MGladbach → M'gladbach y Nottm Forest → Nott'm Forest.
- **Por qué:** la base cambia esos nombres a mitad de 2024/25; sin la tabla, la validación detectaba 21 equipos en la Premier y 19 en la Bundesliga.

## D7 · Corrección manual del partido faltante (02/12/2026)
- **Decisión:** se agrega Mónaco 2–4 PSG (18/12/2024, Ligue 1 2024/25) desde `data/manual/correcciones_partidos.csv`, con su fuente.

## D8 · Momento de decisión: cuota pre-cierre y ventanas de decisión (22/10/2026)
- **Decisión:** el pronóstico se congela con la cuota pre-cierre de football-data (viernes en la tarde para viernes a lunes; martes en la tarde para martes a jueves). Todo pronóstico usa solo resultados de ventanas anteriores.
- **Por qué:** el avance mezclaba "1 hora antes" y "24 horas antes", y apostar al cierre deja el CLV en cero por definición.

## D9 · Vara de mercado con el método de Shin (22/10/2026)
- **Decisión:** las probabilidades del mercado se obtienen con Shin, no con normalización proporcional.
- **Evidencia propia (notebook 02):** para cuotas sobre 8, la proporcional da 8,4%, Shin 7,5% y la frecuencia observada es 7,7%.
- **Limitación:** la base no trae cuotas de cierre; la vara es Bet365 pre-cierre. Con los CSV de football-data (notebook 01, sección 2) se habilitan Pinnacle de cierre y el CLV.

## D10 · Validación temporal secuencial y prueba única (22/10/2026)
- **Decisión:** calentamiento 2007/08–2013/14, entrenamiento 2014/15–2023/24, validación 2024/25 (parada temprana, selección de modelo y umbral), prueba única 2025/26.
- **Disciplina aplicada:** todas las elecciones de hiperparámetros se hicieron sin mirar 2025/26 (ajuste de la LSTM, ξ del Dixon–Coles, K del Elo, búsqueda y calibración del bosque).

## D11 · RPS como métrica principal, log-loss como secundaria, ROI solo descriptivo (22/10/2026)
- **Por qué:** detectar un ROI real de 5% a cuota 3,0 con 80% de potencia exige unas 6.400 apuestas; una temporada tiene 1.752 partidos.
- **Pruebas:** Diebold–Mariano unilateral con corrección de Holm; prueba de inclusión de Fair y Shiller (1990) con un logit ordinal.

## D12 · Señal de tiros al arco en vez de xG (02/12/2026)
- **Decisión:** Understat no es accesible para descarga automática; se usa el plan B del planteamiento: tiros al arco × goles por tiro al arco de la liga.
- **Resultado:** en M2, el peso estimado de los goles es w = 0,56, así que los tiros al arco aportan el 44% de la señal.

## D13 · Ajuste de la LSTM elegido solo con 2024/25 (02/12/2026)
- **Decisión:** memoria de 32 dimensiones, retropropagación truncada de 26 ventanas y sesgo inicial de 1,5 en la compuerta de olvido (variante D de 7, `reportes/ajuste_lstm_validacion.csv`, con el tope de 5 temporadas).
- **Por qué:** con retropropagación de 8 ventanas y sin sesgo de olvido, la red retenía peor la fuerza de un equipo entre temporadas.

## D14 · Calibración del bosque: se compara con no calibrar (26/11/2026, ajustada el 02/12/2026)
- **Plan original:** `CalibratedClassifierCV(FrozenEstimator(bosque))` con una temporada no vista, porque un bosque promedia muchos árboles y casi nunca predice probabilidades cercanas a 0 o 1 (Niculescu-Mizil y Caruana, 2005).
- **Ajuste:** la elección incluye no calibrar y usar esa temporada para entrenar. Medido en 2023/24, sin mirar la validación: con 3 temporadas (v1.0), sin calibrar 0,9787 de log-loss, sigmoide 0,9801, isotónica 1,0000; con 10 temporadas (v1.1), sin calibrar 0,9747, sigmoide 0,9778, isotónica 1,0193.
- **Decisión:** el bosque final no se calibra. Con hojas de al menos 200 partidos sus probabilidades ya son suaves, y calibrar con una sola temporada (1.752 partidos) agrega ruido.
- **Búsqueda:** una primera grilla dejó el óptimo en el borde (hojas de 200); se amplió a 300 y 500. Con ventanas de 5 temporadas quedó `max_features = 0,33`, hojas de 200 y forma corta de 9 partidos (`reportes/rf_busqueda.csv`). La v1.0 entrenaba con 3 temporadas; la v1.1, con 10 (D18). Los hiperparámetros no se volvieron a buscar con 10 temporadas, para no sumar otra selección sobre los mismos datos.

## D15 · Notebooks para el pipeline y funciones en un paquete (02/12/2026)
- **Decisión:** cada etapa es un notebook numerado con resultados ejecutados; las funciones viven en `predictor/` porque las comparten los notebooks, las pruebas y la app de Streamlit. `run_pipeline.py` ejecuta todo en orden.

## D16 · CUDA para la LSTM, CPU para el bosque (26/11/2026)
- **Decisión:** la LSTM elige la GPU si existe (`torch.cuda.is_available()`), procesa en lote los partidos de cada ventana y fija el determinismo. El Random Forest de scikit-learn corre en CPU con todos los núcleos.
- **Medición:** en CPU de 2 núcleos, una época de la LSTM toma unos 2 segundos, así que la GPU es opcional en este tamaño de datos.

## D17 · Amplitud hacia atrás: tope de 5 temporadas, elegida por modelo (02/12/2026; reemplazada por D18)
- **Contexto:** los datos muy antiguos pueden no ayudar a pronosticar, porque el fútbol cambia: la ventaja de local cae con los años (notebook 03) y los planteles se renuevan. Decisión del equipo: a lo más 5 temporadas hacia atrás, y cada modelo puede usar una amplitud distinta.
- **Decisión 1:** cada modelo estima sus parámetros con 3 o 5 temporadas, y elige por separado sin mirar la prueba: M1 y M2 con la NLL de 2024/25; M3 con los pliegues 2020/21–2022/23; el Elo elige K y la ventaja de local con 2019/20–2023/24. El Dixon–Coles estático usa 3 temporadas, y el de pesos descuenta la historia con una vida media de 347 días.
- **Decisión 2:** 2007/08–2013/14 solo inicializan los estados (Elo, Poisson y memoria de la LSTM). No se usan para estimar parámetros, y su efecto se desvanece: en M2, la vida media de un resultado es de unos 27 partidos (~0,7 temporadas), y empezar el calentamiento en 2017/18 cambia la NLL de 2024/25 en 0,001.
- **Literatura y evidencia propia:** [`docs/amplitud_hacia_atras.md`](amplitud_hacia_atras.md).

## D18 · Amplitud hacia atrás con origen móvil y una regla declarada de antemano (02/12/2026, v1.1)
- **Contexto:** el equipo pidió probar más años ("si funciona, se queda; si no, nos quedamos con el actual") y analizar si agregarlos es sobreajuste. La v1.0 elegía la ventana con una sola temporada, lo que expone a sobreajustar la selección (Cawley y Talbot, 2010).
- **Decisión:** estudio de origen móvil (2022/23, 2023/24 y 2024/25; Tashman, 2000) con ventanas de 3, 5, 7 y 10 temporadas y 10 ponderadas por antigüedad (Klinkenberg, 2004). La configuración de la v1.0 es la base; una alternativa la reemplaza solo si baja la pérdida media, gana en al menos 2 de 3 orígenes, pasa Diebold–Mariano unilateral con p < 0,10 y, en M1, supera dos errores estándar del ruido entre semillas. La prueba 2025/26 no participa.
- **Detalles para evitar fugas y selección:** las constantes de liga se calculan solo con temporadas previas a cada origen; M1 elige la época con la temporada anterior a la evaluada; M1 se repite con 3 semillas.
- **Resultado:** M2 se queda en 5 temporadas; M1 pasa a 10 ponderadas; M3 pasa de 3 a 10 (`docs/amplitud_hacia_atras.md`).
- **Sobreajuste:** la brecha entre entrenamiento y validación, descontada la dificultad de cada temporada con el mercado, no crece con la ventana en ningún modelo, y baja en M1 y M2 (notebook 07).
- **Código:** `predictor/amplitud.py`; los resultados quedan en la base (tablas `estudio_*`) y se reutilizan mientras la configuración no cambie.

## D19 · Ensamble de 5 semillas para la LSTM (02/12/2026, v1.1)
- **Contexto:** la NLL de la red cambia de 1 a 3 milésimas según la semilla, lo mismo que las diferencias entre configuraciones.
- **Decisión:** el modelo final promedia las distribuciones de marcador de 5 redes entrenadas con semillas distintas (Lakshminarayanan et al., 2017; Ovadia et al., 2019). En el estudio, el ensamble de 3 semillas bajó la NLL en 0,0022 en los tres orígenes (p < 0,001).
- **Costo:** 5 entrenamientos (unos 4 minutos en CPU). La ablación sigue comparando redes de una semilla.

## D20 · Mejoras de la literatura probadas y descartadas (02/12/2026, v1.1)
- **M2:** puntuación escalada por la inversa de la información de Fisher (Creal, Koopman y Lucas, 2013) y ganancia mayor al inicio de la temporada, inspirada en Glicko (Glickman, 1999). Ninguna cumple la regla.
- **M3:** descomposición ordinal (Frank y Hall, 2001) y pi-ratings (Constantinou y Fenton, 2013), con los parámetros del artículo original. Ninguna cumple la regla. Los pi-ratings mejoraban 2024/25 y empeoraban 2022/23: con una sola temporada de validación se habrían adoptado.
- **Ya incorporadas o futuras:** la proyección por días de M1 equivale al decaimiento de GRU-D y T-LSTM; el promedio simple de la fusión tiene respaldo en el acertijo de la combinación (Claeskens et al., 2016). Quedan como trabajo futuro el pool lineal con transformación beta (Ranjan y Gneiting, 2010), la ventana adaptativa ADWIN para el monitoreo (Bifet y Gavaldà, 2007) y entrenar para descorrelacionarse del mercado (Hubáček et al., 2019a). Detalle: `docs/literatura_mejoras.md`.

## D21 · Regla de apuesta con respaldo teórico (02/12/2026, v1.2)
- **Contexto:** con la LSTM como modelo de decisión, la regla de la v1.0 (R0: apostar si el mejor de 8 umbrales termina la validación con ganancia) indicó apostar por un ROI de +1,5% en 2024/25, y la prueba 2025/26 perdió 18,1%. El equipo pidió probar una regla más estricta, con validación teórica, y adoptarla solo si no es peor que la actual.
- **Decisión:** R1 = R0 y, además, (A) el modelo pronostica mejor que el mercado en la validación (log-loss, Diebold–Mariano unilateral, p < 0,10) y (B) la ganancia del mejor umbral pasa el Reality Check de White (p < 0,10).
- **Teoría:** A es la condición de Kelly: con cuotas justas, la tasa de crecimiento es el log-loss del mercado menos el del modelo (Kelly, 1956; Cover y Thomas, 2006). B corrige el sobreajuste de elegir el mejor de 8 umbrales (White, 2000). La maldición del optimizador (Smith y Winkler, 2006) explica por qué las ventajas grandes de un modelo peor que el mercado son, sobre todo, errores.
- **Prueba:** backtest con origen móvil 2016/17–2024/25 con pronósticos fuera de muestra. R0 apostó en 2 temporadas y perdió 225 unidades (ROI −19%); R1 no apostó nunca. Se adopta R1; en 2024/25 indica no apostar.
- **Ajuste respecto de lo propuesto:** se había propuesto "H4 o ganancia clara"; la condición de Kelly reemplaza a H4 y se exigen ambas (`docs/regla_apuesta.md`). En los datos, ninguna condición se cumplió nunca, así que el resultado no depende de esa elección.
- **Limitación:** la idea surgió después de ver la prueba 2025/26, que ya no sirve para evaluarla; su prueba limpia es la temporada en vivo 2026/27.

## D22 · Tablero de BI con datos exportados y rastreables (02/12/2026, v1.3; la página se reemplaza en la v1.5, D24)
- **Contexto:** el enunciado pide que el flujo llegue "hasta la representación final de la respuesta al problema", como solución de BI/BA. La app Streamlit es un prototipo operativo que hay que instalar y ejecutar; faltaba una vista que se comparta con un enlace, para quien no corre código.
- **Decisión:** tablero en una página web propia (HTML y d3), publicada fuera del repositorio, con 5 pestañas, alimentado por 14 tablas que exporta `predictor/tablero.py` (notebook 08). Cada cifra queda marcada con su archivo, columna y fila, y cada archivo lleva el código que lo generó y su tabla de origen. Los conteos derivados (días con alerta, temporadas con pérdida) son cálculos declarados con la fórmula visible.
- **Alternativas:** Power BI o Tableau (habría que instalar otro programa o publicar los datos abiertamente para compartirlos, y se pierde el vínculo entre cada cifra y el código Python que la produjo); ampliar la app Streamlit (ya cubre el uso operativo, pero exige ejecutarla).
- **Diseño:** primero la respuesta (frase de cabecera e indicadores), después el detalle por pestaña; el mercado como vara en todas las comparaciones; formatos en español; colores con significado fijo (rojo, peor que el mercado o pérdida; verde, mejora).
- **Consecuencias:** los datos son copias fijas que se actualizan volviendo a ejecutar el notebook 08. Quien pueda abrir el tablero puede leer los archivos completos; no contienen datos personales.

## D23 · Plataforma de próximos partidos con índice de riesgo (02/12/2026, v1.4)
- **Contexto:** el equipo pidió un prototipo funcional para el usuario: partidos futuros con su cuota, porcentajes del mejor modelo, un índice de riesgo de 1 a 10 y si se recomienda apostar, "asumiendo que el modelo puede realizar esa distinción".
- **Decisión:** página *Próximos partidos* en la app Streamlit (`predictor/proximos.py`). Datos de football-data.co.uk, la fuente de la base: `fixtures.csv` (calendario con cuotas de Bet365) y los CSV de la temporada (resultados nuevos). Los modelos no se reentrenan: los resultados nuevos actualizan sus estados y los partidos por jugar forman una ventana final.
- **Mejor modelo:** M1 LSTM, el elegido en la validación 2024/25. La fusión tuvo un RPS apenas menor en la prueba (0,2015 frente a 0,2017, sin significancia), pero elegir mirando la prueba la contaminaría.
- **Riesgo:** ⌈10 × (1 − p_min)⌉, con p_min la menor probabilidad de ganar la apuesta candidata entre M1, M2, M3 y el mercado. Criterio maxmin para decidir con varios modelos plausibles (Gilboa y Schmeidler, 1989); el mercado entra porque es el pronóstico mejor calibrado. Alternativas descartadas: la volatilidad del retorno (menos interpretable para el usuario) y el desacuerdo entre modelos solo (ignora que un batacazo se pierde casi siempre).
- **Validación:** la plataforma reproduce exactamente los pronósticos del pipeline en una fecha simulada; fuera de muestra (2015/16–2024/25), la pérdida real sube con el índice y coincide con la probabilidad pesimista en cada nivel (notebook 09).
- **Recomendación:** regla por partido de la v1.0 (ventaja de M1 ≥ 20%, un cuarto de Kelly con tope de 2%), como pidió el equipo. Se advierte en la página que la evidencia no la respalda y se ofrece un interruptor para aplicar R1, la regla validada, que indica no apostar.

## D24 · Tablero de BI dentro de la app (02/12/2026, v1.5)
- **Contexto:** la página del tablero de la v1.3 se publicaba fuera del repositorio y su código dependía de ese entorno de publicación: no se podía abrir al clonar el repositorio y su enlace era privado.
- **Decisión:** el tablero pasa a ser la página *Tablero de BI* de la app Streamlit (`app/tablero_bi.py`), con las mismas 5 pestañas y los mismos 14 archivos JSON del notebook 08. Cada sección tiene un desplegable *Origen de los datos* con el código que generó su tabla y su entrada en la base. Se elimina la carpeta `tablero/`.
- **Alternativas:** una página HTML estática que lea los JSON (el navegador exige un servidor local para leer archivos, y se mantendría una segunda base de código); Power BI o Tableau (otro programa y sin vínculo con el código Python).
- **Consecuencias:** todo corre con `streamlit run app/app.py` desde el repositorio. Para compartirlo con un enlace, la app se puede publicar desde el repositorio público (por ejemplo, en Streamlit Community Cloud). Las pruebas cargan cada archivo del tablero y ejecutan cada página de la app.
