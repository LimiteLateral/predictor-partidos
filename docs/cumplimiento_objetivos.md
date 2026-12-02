# Cumplimiento de los objetivos del enunciado

Documento pedido en las instrucciones adicionales del enunciado ("Trabajo BI-ML 2026-1"). Cada fila indica dónde se cumple el objetivo o el criterio de la rúbrica.

## Objetivos

| Objetivo del enunciado | Cómo se cumple | Dónde |
| --- | --- | --- |
| Conceptualizar un problema o necesidad que se aborde con un flujo de análisis de datos | Apostador informado que necesita probabilidades mejores que las del mercado y una regla de apuesta | README, "Problema y solución"; planteamiento revisado |
| Conceptualizar una solución concreta e indicar herramientas | Pipeline ETL → DuckDB → modelos → capa de decisión → Streamlit; Python, PyTorch (CUDA), scikit-learn, numba, DuckDB, Streamlit | README, "Arquitectura" y `requirements.txt` |
| Estrategia multietapa: exploración descriptiva → modelos ML/DL → prototipo | 01 describe los datos; 02–05 estiman controles, Poisson dinámico, LSTM y Random Forest; 06 evalúa y define la capa de decisión; 07 analiza la amplitud hacia atrás y el sobreajuste; 08 exporta los datos del tablero de BI; 09 valida la plataforma; la app es el prototipo funcional (página Próximos partidos: partidos por jugar con cuotas, probabilidades, riesgo y recomendación) | `notebooks/01` a `09`, `app/app.py`, `app/tablero_bi.py` |
| Entregar la solución como paquete de herramientas y flujo | Paquete `predictor/`, notebooks numerados y `run_pipeline.py`, que ejecuta todo en orden | Raíz del repositorio |
| Reflexión final y defensa | Resultados, hipótesis y limitaciones | README, "Resultados" y "Limitaciones"; `reportes/resultados.md` |

## Actividad

| Exigencia | Evidencia |
| --- | --- |
| Proceso ETL | Notebook 01: descarga con huella SHA-256, regla de temporada, tabla maestra de nombres, corrección con fuente, validación de conteos y llaves |
| Arquitectura ML/DL | LSTM con memoria por equipo en PyTorch (notebook 04) y Random Forest (notebook 05) |
| Entrenamiento y validación | Validación temporal secuencial; arquitectura de la LSTM ajustada con 2024/25; amplitud hacia atrás y mejoras de la literatura elegidas con origen móvil (2022/23–2024/25) y una regla declarada de antemano (notebooks 03–05 y 07); prueba única 2025/26; pruebas de Diebold–Mariano e inclusión (notebook 06) |
| Representación final de la respuesta al problema, como solución de BI/BA ("Contexto" y "Actividad" del enunciado) | Tablero de BI con 5 pestañas (Resumen, Modelos, Apuestas, Monitoreo y Partidos), alimentado por 14 tablas que exporta el notebook 08 con su código de origen; cada cifra se rastrea hasta la base. Es la página *Tablero de BI* de la app; descripción en el README, "Tablero de BI"; código en `app/tablero_bi.py`; decisiones D22 y D24 |
| Pipeline mantenible en el tiempo | Cada fecha agrega una actualización de estados sin reentrenar; base DuckDB; monitoreo de RPS frente al mercado con alerta; pruebas automáticas (`tests/`) |

## Entregable e instrucciones adicionales

| Exigencia | Evidencia |
| --- | --- |
| Repositorio con archivos de trabajo | Este repositorio |
| README con historial de versión y decisiones técnicas y metodológicas | README, "Historial de versiones"; `docs/decisiones.md` |
| Presentación con demo | Demo: `streamlit run app/app.py` (páginas Próximos partidos, Tablero de BI, Ficha del equipo, Desempeño y Backtest; la demostración sin internet sirve si no hay conexión) |
| Control de versión de códigos y bases de datos | Git; `data/predictor.duckdb` y `data/processed/` versionados; copia cruda descrita en `data/raw/MANIFEST.json` |
| Validar decisiones técnicas con el profesor | Preguntas del planteamiento revisado; sugerencias incorporadas: LSTM (v0.3) y Random Forest (v0.4) |
| Registro de decisiones (issues o README) | `docs/decisiones.md`, con formato listo para abrir como issues |

## Rúbrica

| Ítem | Dónde se responde |
| --- | --- |
| Formato general y fuentes referenciadas | README, "Referencias"; fuentes citadas en cada notebook; revisión de literatura en `docs/literatura_mejoras.md` |
| Manejo del pipeline según decisiones metodológicas y de bases de datos | Notebook 01, README "Datos" (tablas de la base) y `docs/decisiones.md` |
| Claridad del problema y la solución | README, "Problema y solución" |
| Esquema de arquitectura BI/BA | README, "Arquitectura BI/BA" (diagrama) |
| Usuarios potenciales y manejo de riesgos | README, "Usuarios y riesgos" |
| Presentación clara y en tiempo | Pendiente: presentación del equipo con la demo de la app |
