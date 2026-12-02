# Amplitud hacia atrás: cuánta historia usar (v1.1)

**Decisión.** Cada modelo elige con cuántas temporadas estima sus parámetros mediante un estudio de origen móvil y una regla declarada antes de ver los resultados. La configuración de la v1.0 (a lo más 5 temporadas) es la base: una alternativa la reemplaza solo si gana con claridad. Resultado:

| Modelo | v1.0 | v1.1 | Por qué |
| --- | --- | --- | --- |
| M2 Poisson dinámico | 5 temporadas | **5 temporadas** | Ninguna ventana cumple la regla: diferencias de milésimas que cambian de signo |
| M1 LSTM | 5 temporadas, 1 semilla | **10 temporadas ponderadas (vida media 3) y ensamble de 5 semillas** | Mejora en los 3 orígenes, por encima del ruido entre semillas |
| M3 Random Forest | 3 temporadas | **10 temporadas** | Mejora en los 3 orígenes, p < 0,001 |

Las temporadas 2007/08 y 2008/09 solo calientan los estados; ninguna ventana empieza antes de 2009/10. Los controles (Elo y Dixon–Coles) no cambian.

## Diseño del estudio

- **Origen móvil** (Tashman, 2000): se pronostican 2022/23, 2023/24 y 2024/25, cada una solo con datos anteriores. La prueba 2025/26 no participa.
- **Candidatas:** 3, 5, 7 y 10 temporadas, y 10 ponderadas con peso 0,5^(antigüedad/3) (Klinkenberg, 2004). Además, "5 antiguas" (de hace 6 a 10 temporadas) para medir la deriva; no compite.
- **M2 y M3** se estiman con la ventana que termina en o − 1 y se evalúan en o. **M1** entrena con la ventana que termina en o − 2, elige la época con o − 1 y se evalúa en o, para que la temporada evaluada no participe en la parada temprana. M1 se repite con 3 semillas.
- **Sin fuga de información:** las constantes de liga (goles medios, goles por tiro al arco) se calculan solo con temporadas anteriores a cada origen.
- **Regla:** una alternativa reemplaza a la base si (1) baja la pérdida media de los tres orígenes, (2) la baja en al menos 2 de los 3, (3) Diebold–Mariano unilateral con p < 0,10 y (4) en M1, la mejora supera dos errores estándar del ruido entre semillas. Pérdida: NLL del marcador en M1 y M2; log-loss L–E–V en M3.

## Resultados (pérdida media de validación, tres orígenes)

| Ventana | M2 (NLL) | M1 (NLL, media de 3 semillas) | M3 (log-loss) |
| --- | --- | --- | --- |
| 3 | 2,9122 | 2,9262 | 0,98369 (base) |
| 5 | 2,9119 (base) | 2,9251 (base) | 0,98128 |
| 7 | 2,9115 | 2,9218 | 0,98062 |
| 10 | 2,9115 | 2,9238 | **0,97989** |
| 10 ponderadas | 2,9115 | **2,9222** | 0,97991 |
| Decisión | 5 | 10 ponderadas | 10 |

Detalle por origen, p-valores y orígenes ganados: `reportes/m2_amplitud.csv`, `reportes/lstm_amplitud.csv` y `reportes/rf_amplitud.csv`.

- **M2:** 7 y 10 temporadas bajan la NLL media en menos de una milésima y ganan en un solo origen. Los estados se actualizan partido a partido con toda la historia; la ventana solo estima 8 parámetros de la dinámica, que cambian poco entre épocas.
- **M1:** 10 ponderadas baja la NLL en los tres orígenes (−0,0029, p = 0,02) y supera el ruido entre semillas. 7 temporadas baja un poco más la media (−0,0032), pero con más ruido entre semillas, y no pasa la regla.
- **M3:** 5, 7, 10 y 10 ponderadas le ganan a 3 en los tres orígenes. Con hojas de al menos 200 partidos, 3 temporadas dan árboles muy gruesos.

## ¿Agregar años es sobreajuste?

No. El análisis completo está en el notebook 07; en resumen:

1. **Teoría.** Con un modelo fijo, más datos bajan la varianza de la estimación y, con ella, el sobreajuste. Los riesgos de usar más años son otros: la deriva (sesgo por datos de otra época) y el sobreajuste en la selección (elegir la ventana con una sola temporada premia el azar).
2. **Brecha de generalización.** La brecha cruda (log-loss de validación menos el de entrenamiento) crece con la ventana, pero eso pasa porque las ventanas largas suman temporadas más fáciles de pronosticar. Descontada la dificultad de cada temporada con el mercado (exceso de log-loss sobre Bet365 sin margen), la brecha no crece en el bosque y baja en M2 y M1:

| Brecha ajustada (× 1000) | 3 | 5 | 7 | 10 | 10 ponderadas |
| --- | --- | --- | --- | --- | --- |
| M2 | 3,8 | 3,4 | 1,8 | 2,1 | 2,2 |
| M1 | 7,1 | 4,2 | 2,3 | 2,7 | 3,7 |
| M3 | 16,1 | 14,4 | 14,3 | 15,2 | 12,7 |

3. **Deriva.** Existe pero es lenta. La ventaja de local bajó de unos 0,4 goles por partido a fines de la década de 2000 a cerca de 0,3, con mínimos en 2020/21 (a puertas cerradas) y 2024/25. Aun así, 5 temporadas de hace 6 a 10 años pronostican casi igual que 5 recientes: 0,002 peor en log-loss en el bosque, y en M2 ganan en un origen y pierden en dos.
4. **Selección.** La ventana ganadora cambia de un origen a otro cuando las diferencias son pequeñas; por eso la regla exige ganar en 2 de 3 orígenes y superar el ruido. Los pi-ratings son el ejemplo: mejoraban 2024/25 y empeoraban 2022/23.

## Qué dice la literatura

| Fuente | Contexto | Hallazgo |
| --- | --- | --- |
| [Dixon y Coles (1997)](https://research-information.bris.ac.uk/en/publications/modelling-association-football-scores-and-inefficiencies-in-the-f/) | Poisson con pesos temporales, ligas inglesas | El descuento elegido por verosimilitud predictiva equivale a una vida media de un año |
| [Ley, Van de Wiele y Van Eetvelde (2019)](https://arxiv.org/pdf/1705.09575) | 10 modelos de fuerza, Premier League y selecciones | Premier League: vida media óptima de 390 días, con dos años de datos |
| [Estudio de la Serie A (arXiv:2608.11505)](https://arxiv.org/pdf/2608.11505) | Dixon–Coles frente al precio de cierre | ξ = 0,002 por día, vida media de 347 días |
| Klinkenberg (2004) | Aprendizaje con deriva de concepto | Elegir el tamaño de la ventana o los pesos por antigüedad minimizando el error de generalización estimado |
| [Koren (2009)](https://doi.org/10.1145/1557019.1557072) | Sistema de recomendación (premio Netflix) | Modelar la deriva permite usar todos los datos en vez de descartar los antiguos |
| [Gama et al. (2014)](https://doi.org/10.1145/2523813) | Revisión de deriva de concepto | Ventanas, olvido gradual y detección de cambios como respuestas |
| [Cawley y Talbot (2010)](https://jmlr.org/papers/v11/cawley10a.html) | Selección de modelos | Elegir con un criterio ruidoso sobreajusta la selección |

**Matiz.** La vida media de un año de Dixon y Coles se refiere a cuánto pesa un partido en la fuerza estimada de un equipo. En M1 y M2 eso lo resuelven los estados, que se actualizan con cada partido (la memoria efectiva de M2 es de unos 27 partidos, ~0,7 temporadas). La ventana decide otra cosa: con cuántos datos se estiman los parámetros que describen cómo funciona el fútbol en general (la regla de actualización, los pesos de la red, la relación entre variables y resultado en el bosque), que cambian lento. Para ellos, más datos reducen la varianza. Por eso la v1.0 tenía razón en usar memoria corta para la fuerza de los equipos, pero el tope de 5 temporadas les costaba precisión a la red y al bosque.

Otros resultados que siguen vigentes:
- **Dixon–Coles con pesos:** ξ elegido en 2023/24 = 0,002 por día (vida media de 347 días).
- **Calentamiento:** empezar los estados en 2017/18 en vez de 2007/08 casi no cambia la NLL de M2 en 2024/25: los datos antiguos solo inicializan los estados.

Las referencias completas están en `docs/literatura_mejoras.md`.
