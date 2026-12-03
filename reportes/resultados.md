# Resultados (generado por notebooks/06_evaluacion_decision.ipynb)

Modelo elegido en 2024/25 para la capa de decisión: **M1 LSTM**.

## RPS y log-loss

| Modelo | RPS 2024/25 | RPS 2025/26 | Log-loss 2024/25 | Log-loss 2025/26 |
| --- | --- | --- | --- | --- |
| Mercado (Bet365 Shin) | 0.19423 | 0.19762 | 0.9633 | 0.9784 |
| M1 LSTM | 0.19766 | 0.20170 | 0.9765 | 0.9913 |
| Fusión M1+M2+M3 | 0.19796 | 0.20147 | 0.9767 | 0.9905 |
| M2 Poisson dinámico | 0.19896 | 0.20185 | 0.9787 | 0.9926 |
| Elo | 0.19942 | 0.20392 | 0.9815 | 0.9977 |
| M3 Random Forest | 0.19971 | 0.20324 | 0.9828 | 0.9953 |
| Dixon–Coles con pesos | 0.19995 | 0.20274 | 0.9824 | 0.9952 |
| Dixon–Coles estático | 0.20424 | 0.20539 | 0.9946 | 1.0024 |

## Pruebas de hipótesis (2025/26, Diebold–Mariano unilateral, Holm)

| Hipótesis | A | B | Dif. RPS (A−B) | p | p Holm |
| --- | --- | --- | --- | --- | --- |
| H1 | M1 LSTM | Dixon–Coles estático | -0.00369 | 0.009 | 0.044 |
| H1 | M1 LSTM | Elo | -0.00222 | 0.022 | 0.066 |
| H1 | M2 Poisson dinámico | Dixon–Coles estático | -0.00354 | 0.001 | 0.005 |
| H1 | M2 Poisson dinámico | Elo | -0.00207 | 0.011 | 0.046 |
| H1 | M3 Random Forest | Dixon–Coles estático | -0.00215 | 0.056 | 0.113 |
| H1 | M3 Random Forest | Elo | -0.00068 | 0.137 | 0.137 |
| H2 | M1 LSTM | M3 Random Forest | -0.00154 | 0.063 | 0.126 |
| H2 | M2 Poisson dinámico | M3 Random Forest | -0.00139 | 0.068 | 0.126 |
| H3 | M1 LSTM | M2 Poisson dinámico | -0.00015 | 0.428 | 0.428 |

## H4: inclusión frente al mercado

| Temporada | Modelo | Coef. modelo | EE | p unilateral |
| --- | --- | --- | --- | --- |
| 2024/25 | M1 LSTM | -0.051 | 0.140 | 0.641 |
| 2024/25 | M2 Poisson dinámico | -0.252 | 0.175 | 0.925 |
| 2024/25 | M3 Random Forest | -0.268 | 0.152 | 0.961 |
| 2025/26 | M1 LSTM | -0.075 | 0.141 | 0.704 |
| 2025/26 | M2 Poisson dinámico | -0.091 | 0.167 | 0.707 |
| 2025/26 | M3 Random Forest | -0.219 | 0.131 | 0.953 |

## Regla de apuesta (backtest 2016/17–2024/25, procedimiento de producción)

| Regla | Temporadas que apuesta | Apuestas | Ganancia (unidades) | Crecimiento de la banca (log) |
| --- | --- | --- | --- | --- |
| R0 | 2 | 1186 | -225.3 | -4.287 |
| R1 | 0 | 0 | +0.0 | +0.000 |

Regla adoptada: **R1**. En 2024/25: A (modelo mejor que el mercado) p = 1.000; B (Reality Check) p = 0.709; R0 apostaría: sí; recomendación: no apostar.

## Capa de decisión

Umbral elegido en 2024/25: 20% (banca final con Kelly en validación: 116.2).
Prueba 2025/26: 310 apuestas, ROI -0.1812 (IC 95% -0.3708 a 0.0213), acierto 0.219, cuota media 4.86; las mismas apuestas a la cuota máxima darían un ROI de -0.1552.
Banca final con un cuarto de Kelly: 42.2 (inicio 100).