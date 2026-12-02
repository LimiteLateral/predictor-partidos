# Amplitud hacia atrás: cuánta historia usar

**Decisión:** cada modelo estima sus parámetros con a lo más 5 temporadas, y cada uno elige por separado si usa 3 o 5, sin mirar la temporada de prueba. Las temporadas anteriores (2007/08–2013/14) solo inicializan los estados dinámicos.

## Qué dice la literatura

| Fuente | Contexto | Hallazgo |
| --- | --- | --- |
| [Dixon y Coles (1997)](https://research-information.bris.ac.uk/en/publications/modelling-association-football-scores-and-inefficiencies-in-the-f/) | Poisson con pesos temporales, ligas inglesas | El descuento ξ = 0,0065 por media semana, elegido por verosimilitud predictiva, equivale a una vida media de un año ([descripción en arXiv:2605.16066](https://arxiv.org/pdf/2605.16066)) |
| [Ley, Van de Wiele y Van Eetvelde (2019)](https://arxiv.org/pdf/1705.09575) | 10 modelos de fuerza, Premier League y selecciones | Premier League: vida media óptima de 390 días (RPS 0,1953), entrenando con dos años de datos. Selecciones, que juegan menos: vida media de 3 años con 8 años de datos |
| [Estudio de la Serie A (arXiv:2608.11505)](https://arxiv.org/pdf/2608.11505) | Dixon–Coles frente al precio de cierre | ξ elegido en validación: 0,002 por día, vida media de 347 días |
| [Bunker, Yeung y Fujii (2024)](https://arxiv.org/pdf/2403.07669) | Revisión de aprendizaje automático para fútbol | Las temporadas más antiguas pierden relevancia por cambios en los planteles y en la fuerza de los equipos |
| Ranking FIFA anterior a 2018 ([descrito en Ley et al., 2019](https://arxiv.org/pdf/1705.09575v2)) | Selecciones | Usaba solo 4 años, con pesos de 50%, 25%, 15% y 10%; se le critica que el decaimiento es arbitrario, no que sea corto |

Con una vida media de un año, un partido de hace 5 años pesa 2⁻⁵ ≈ 3% de uno reciente. Un tope de 5 temporadas no pierde información relevante para estimar la fuerza de los equipos.

## Evidencia propia (validación, sin mirar 2025/26)

| Modelo | 3 temporadas | 5 temporadas | Referencia fuera del tope | Elegida |
| --- | --- | --- | --- | --- |
| M2 Poisson dinámico (NLL 2024/25) | 2,9051 | **2,9047** | 10 temporadas: 2,9048 | 5 |
| M1 LSTM (NLL 2024/25) | 2,9205 | **2,9158** | 10 temporadas: 2,9109 | 5 |
| M3 Random Forest (log-loss, pliegues 2020/21–2022/23) | **0,9960** | 0,9961 | todas desde 2014/15: 0,9945 | 3 |

Otros resultados:
- **Dixon–Coles con pesos:** ξ elegido en 2023/24 = 0,002 por día, igual que en el estudio de la Serie A (vida media de 347 días).
- **Memoria efectiva de M2:** el peso de un resultado en el estado de un equipo cae a la mitad en unos 27 partidos (~0,7 temporadas).
- **Calentamiento:** empezar los estados en 2017/18 en vez de 2007/08 cambia la NLL de M2 en 2024/25 de 2,9047 a 2,9057. Los datos antiguos solo inicializan los estados.

## Lectura

- Para el Poisson dinámico, 3, 5 o 10 temporadas dan prácticamente lo mismo: la fuerza de los equipos depende de los últimos partidos, y la literatura y los datos coinciden.
- La LSTM y el Random Forest sí pierden algo con el tope: 0,005 de NLL la red y 0,0016 de log-loss el bosque, frente a usar más temporadas. Son modelos que aprenden patrones generales (cómo se traduce la forma o el Elo en resultados), y más ejemplos les reducen la varianza.

## Matiz

El tope tiene sentido para lo que describe a los equipos (su fuerza), que cambia rápido. Los parámetros estructurales, como la regla con que se actualiza la fuerza o los pesos de la red, describen cómo funciona el fútbol en general y cambian lento. Para ellos, más datos reducen la varianza de la estimación. Por eso la tabla muestra 10 temporadas como referencia: si un modelo mejora mucho con más historia, el costo del tope queda a la vista. El tope se cambia en `predictor/config.py` (`MAX_TEMPORADAS`).
