# Resultados (generado por notebooks/06_evaluacion_decision.ipynb)

Modelo elegido en 2024/25 para la capa de decisión: **M2 Poisson dinámico**.

## RPS y log-loss

| Modelo | RPS 2024/25 | RPS 2025/26 | Log-loss 2024/25 | Log-loss 2025/26 |
| --- | --- | --- | --- | --- |
| Mercado (Bet365 Shin) | 0.19423 | 0.19762 | 0.9633 | 0.9784 |
| M2 Poisson dinámico | 0.19896 | 0.20185 | 0.9787 | 0.9926 |
| Fusión M1+M2+M3 | 0.19909 | 0.20171 | 0.9805 | 0.9909 |
| Elo | 0.19942 | 0.20392 | 0.9815 | 0.9977 |
| Dixon–Coles con pesos | 0.19995 | 0.20274 | 0.9824 | 0.9952 |
| M3 Random Forest | 0.20056 | 0.20375 | 0.9864 | 0.9960 |
| M1 LSTM | 0.20089 | 0.20269 | 0.9864 | 0.9943 |
| Dixon–Coles estático | 0.20424 | 0.20539 | 0.9946 | 1.0024 |

## Pruebas de hipótesis (2025/26, Diebold–Mariano unilateral, Holm)

| Hipótesis | A | B | Dif. RPS (A−B) | p | p Holm |
| --- | --- | --- | --- | --- | --- |
| H1 | M1 LSTM | Dixon–Coles estático | -0.00270 | 0.060 | 0.240 |
| H1 | M1 LSTM | Elo | -0.00123 | 0.191 | 0.382 |
| H1 | M2 Poisson dinámico | Dixon–Coles estático | -0.00354 | 0.001 | 0.005 |
| H1 | M2 Poisson dinámico | Elo | -0.00207 | 0.011 | 0.057 |
| H1 | M3 Random Forest | Dixon–Coles estático | -0.00164 | 0.126 | 0.378 |
| H1 | M3 Random Forest | Elo | -0.00017 | 0.412 | 0.412 |
| H2 | M1 LSTM | M3 Random Forest | -0.00106 | 0.195 | 0.195 |
| H2 | M2 Poisson dinámico | M3 Random Forest | -0.00190 | 0.026 | 0.053 |
| H3 | M1 LSTM | M2 Poisson dinámico | +0.00084 | 0.799 | 0.799 |

## H4: inclusión frente al mercado

| Temporada | Modelo | Coef. modelo | EE | p unilateral |
| --- | --- | --- | --- | --- |
| 2024/25 | M1 LSTM | -0.238 | 0.135 | 0.961 |
| 2024/25 | M2 Poisson dinámico | -0.252 | 0.175 | 0.925 |
| 2024/25 | M3 Random Forest | -0.256 | 0.146 | 0.960 |
| 2025/26 | M1 LSTM | -0.069 | 0.139 | 0.689 |
| 2025/26 | M2 Poisson dinámico | -0.091 | 0.167 | 0.707 |
| 2025/26 | M3 Random Forest | -0.177 | 0.122 | 0.925 |

## Capa de decisión

Umbral elegido en 2024/25: 20% (banca final con Kelly en validación: 24.7).
Prueba 2025/26: 326 apuestas, ROI 0.0167 (IC 95% -0.2159 a 0.2686), acierto 0.196, cuota media 6.24; las mismas apuestas a la cuota máxima darían un ROI de 0.0568.
Banca final con un cuarto de Kelly: 70.3 (inicio 100).