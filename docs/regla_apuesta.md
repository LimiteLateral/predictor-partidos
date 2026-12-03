# Regla de apuesta: validación teórica y prueba (v1.2)

**Decisión.** Se adopta una regla más estricta (R1): se apuesta solo si, en la temporada de validación, (A) el modelo pronostica mejor que el mercado y (B) la ganancia del mejor umbral no se explica por haberlo elegido entre 8. En un backtest de 2016/17 a 2024/25, la regla anterior (R0) apostó en 2 temporadas y perdió 225 unidades; R1 no apostó nunca. Con R1, la recomendación para 2025/26 en adelante es no apostar.

## Por qué hacía falta

En la v1.1, la LSTM pasó a ser el modelo de decisión. La regla R0 (apostar si el umbral con mayor banca en 2024/25 termina sobre 100) encontró que el umbral de 20% ganaba poco en la validación (370 apuestas, ROI +1,5%, banca de 100 a 116) e indicó apostar. En la prueba 2025/26, esas 310 apuestas perdieron 18,1% y la banca con un cuarto de Kelly cayó a 42. Dos cosas fallaban: el umbral se elegía entre 8 con una sola temporada, y ningún modelo pronostica mejor que el mercado (H4).

## Validación teórica

### 1. Kelly y la teoría de la información: solo gana quien pronostica mejor que la casa

Sea un partido con resultados L, E y V, probabilidades verdaderas p, probabilidades del mercado sin margen q y del modelo p̂. Si las cuotas son justas (o = 1/q) y el apostador reparte toda su banca en proporción a p̂ (la apuesta de Kelly), su banca se multiplica por p̂(Y)/q(Y) cuando el resultado es Y. La tasa de crecimiento esperada es

W = E[log p̂(Y) − log q(Y)] = D(p‖q) − D(p‖p̂) = LL(q) − LL(p̂),

donde D es la divergencia de Kullback–Leibler y LL el log-loss esperado. Es el resultado de Kelly (1956), en la forma de Cover y Thomas (2006, cap. 6): la tasa de crecimiento es la diferencia entre lo lejos que está la casa de la verdad y lo lejos que está el apostador. Por lo tanto, **el capital crece en el largo plazo solo si el apostador conoce p mejor que la casa**. Con cuotas reales, que incluyen un margen m, se resta además log(1 + m).

Esto se puede medir. Con los pronósticos fuera de muestra de 2015/16 a 2024/25:

- LL(q) − LL(p̂) es negativo para los cuatro modelos en las diez temporadas, entre −0,005 y −0,024 por partido (`reportes/regla_apuesta_kelly.csv`).
- El margen de Bet365, log(Σ 1/cuota), es de 0,043 a 0,047 por partido (0,054 en 2025/26).

Apostar a todo en proporción a las probabilidades del modelo perdería, en esperanza, entre 5 y 7 centésimas de log-banca por partido. `tests/test_basicos.py` verifica numéricamente la identidad W = LL(q) − LL(p̂).

La estrategia del proyecto es selectiva (solo apuesta si la ventaja supera un umbral), así que la igualdad no es exacta. Pero el teorema dice de dónde tendría que salir una ventaja: el modelo tiene que saber algo que el precio no sabe. Esa es la condición A.

### 2. La maldición del optimizador: las ventajas grandes son, sobre todo, errores del modelo

Smith y Winkler (2006) muestran que, si se eligen las alternativas con mayor valor estimado, el valor real de las elegidas queda en promedio bajo lo estimado, aunque las estimaciones no tengan sesgo. En apuestas, los resultados cuya probabilidad está sobreestimada parecen más convenientes de lo que son y reciben apuestas más grandes (Metel, 2017). Si el modelo es peor que el mercado, la diferencia entre ambos es más ruido del modelo que información, y filtrar por ventaja alta selecciona justamente ese ruido.

Evidencia, con todas las temporadas fuera de muestra (`reportes/regla_apuesta_ventaja.csv`):

| Ventaja estimada (tramo) | M1 LSTM | M2 Poisson dinámico | M3 Random Forest | Fusión |
| --- | --- | --- | --- | --- |
| 0% a 5% | −7,5% | −11,1% | −5,4% | −11,5% |
| 5% a 10% | −6,4% | −13,1% | −6,2% | −11,4% |
| 10% a 20% | −11,1% | −12,5% | −7,1% | −10,2% |
| 20% a 40% | −14,4% | −8,9% | −13,9% | −10,2% |
| 40% o más | −16,2% | −15,5% | −8,2% | −16,4% |

Si las ventajas fueran reales, el ROI de cada tramo se parecería a su ventaja estimada. En cambio, es negativo en todos los tramos, y los tramos de mayor ventaja no rinden mejor que los de menor ventaja.

### 3. Sobreajuste en la selección de reglas: el Reality Check de White

Si se prueban varias reglas con los mismos datos, la mejor parece rentable aunque ninguna lo sea. White (2000) propone el Reality Check: contrastar que la mejor regla encontrada en una búsqueda no supera al punto de referencia, teniendo en cuenta toda la búsqueda; Sullivan, Timmermann y White (1999) lo aplicaron a reglas de trading técnico. Aquí la referencia es no apostar (ganancia 0) y la búsqueda son los 8 umbrales:

- H0: ningún umbral tiene ganancia esperada positiva.
- Estadístico: el máximo, sobre los 8 umbrales, de √n veces la ganancia media por partido con apuesta fija.
- Distribución bajo H0: bootstrap de las ganancias centradas, remuestreando ventanas de decisión completas (los partidos de una misma fecha no son del todo independientes).

En 2024/25, el umbral de 20% ganó +1,5%, pero su p-valor del Reality Check es 0,71: una ganancia así aparece por azar con frecuencia cuando se elige la mejor de 8. Esa es la condición B.

### 4. Kelly con incertidumbre

Baker y McHale (2013) muestran que, cuando la probabilidad de ganar es una estimación, la apuesta de Kelly debe achicarse para rendir bien fuera de muestra. El cuarto de Kelly con tope de 2% del proyecto es un achicamiento fijo; las condiciones A y B son el extremo: si no hay evidencia de ventaja, el monto es cero.

### 5. Contexto: los mercados de fútbol son difíciles de batir

Angelini y De Angelis (2019) evalúan 41 casas en 11 ligas europeas durante 11 temporadas y encuentran distintos grados de eficiencia: con las mejores cuotas, 8 de los 11 mercados son eficientes. Una ventaja es posible, pero rara; por eso la regla exige evidencia antes de apostar.

## La regla

- **R0 (v1.0):** en la validación, se elige el umbral de ventaja con mayor banca final (un cuarto de Kelly, tope de 2%, al menos 100 apuestas). Se apuesta si esa banca termina sobre 100.
- **R1 (v1.2):** R0 y, además:
  - **A.** El modelo tiene menor log-loss que el mercado sin margen en la validación (Diebold–Mariano unilateral, p < 0,10).
  - **B.** La ganancia del mejor umbral pasa el Reality Check de White (p < 0,10).

Se exigen ambas condiciones. Antes, en la v1.1, propuse "A o B" con la prueba H4 en lugar de A; al revisar la teoría ajusté dos cosas. H4 indica si el modelo aporta información cuando se combina con el mercado, lo que justificaría apostar con un pronóstico combinado, no con el del modelo solo; para apostar con el modelo, la condición de Kelly es que pronostique mejor que la casa. Y cada condición cubre un riesgo distinto: A, que exista una fuente de ventaja; B, que la ganancia observada no sea azar de la selección. En los datos, el resultado es el mismo con "y" o con "o": ninguna condición se cumplió nunca.

Código: `predictor/regla_apuesta.py`; notebook 06, sección 5.

## Prueba empírica: backtest con origen móvil

**Diseño, declarado antes de ver los resultados.**

- Para cada temporada de apuesta, de 2016/17 a 2024/25, la regla decide con la temporada anterior y se aplica en la siguiente.
- Los pronósticos son fuera de muestra: cada temporada se pronostica con la configuración final de cada modelo re-estimada solo con temporadas anteriores (M1 con 3 semillas).
- El procedimiento de producción elige cada año el modelo con menor RPS en la validación, como el notebook 06; también se reporta cada modelo por separado.
- Cada temporada empieza con banca 100.
- **Criterio:** R1 se adopta salvo que sea peor que R0, es decir, salvo que el crecimiento total de su banca (suma de log(banca final/100)) sea menor que el de R0.
- La prueba 2025/26 no participa.

**Resultado** (`reportes/regla_apuesta_backtest.csv`):

| Procedimiento | Temporadas que apuesta R0 | Apuestas R0 | Ganancia R0 (unidades) | Crecimiento log R0 | Temporadas que apuesta R1 | Ganancia R1 |
| --- | --- | --- | --- | --- | --- | --- |
| Producción | 2 | 1.186 | −225,3 | −4,29 | 0 | 0 |
| M1 LSTM | 0 | 0 | 0 | 0 | 0 | 0 |
| M2 Poisson dinámico | 1 | 453 | −26,6 | −1,06 | 0 | 0 |
| M3 Random Forest | 2 | 1.293 | −255,5 | −4,55 | 0 | 0 |
| Fusión | 1 | 434 | −39,1 | −1,00 | 0 | 0 |

- En producción, R0 apostó en 2020/21 (con M2) y en 2023/24 (con el bosque), en ambos casos justo después de una validación con ganancia, y perdió en las dos (ROI −19%; bancas finales de 35 y 4 sobre 100). Una ganancia pasada en una temporada no anticipa la siguiente.
- La condición A no se cumplió en ninguna temporada para ningún modelo (p ≥ 0,90), y la B tampoco (el menor p fue 0,25).
- Apostar siempre con el umbral elegido habría perdido en 8 de las 9 temporadas (−497 unidades en 3.998 apuestas, en producción).

R1 no es peor que R0; es mejor. **Se adopta R1.** En 2024/25, R0 habría apostado, pero A (p = 1,000) y B (p = 0,709) no se cumplen: la recomendación es no apostar.

## Limitaciones

- La idea de una regla más estricta surgió después de ver la prueba 2025/26. Esa temporada ya no sirve para evaluar R1; la evidencia a su favor es la teoría y el backtest, y su prueba limpia será la temporada en vivo 2026/27.
- En el backtest, R0 apostó pocas veces, así que la comparación entre reglas descansa en pocas temporadas. Lo que la refuerza es que las tres piezas de evidencia apuntan al mismo lado: la condición de Kelly falla siempre, la curva de ventajas muestra la maldición del optimizador y apostar siempre pierde en 8 de 9 temporadas.
- La arquitectura de la LSTM y los hiperparámetros del bosque se eligieron con temporadas hasta 2024/25, así que los pronósticos de las primeras temporadas del backtest tienen algo de información futura. Eso afecta a los pronósticos, no a la comparación entre reglas, que usan los mismos.
- En producción, M1 es un ensamble de 5 redes; en el backtest, de 3.

## Referencias

- Angelini, G. y De Angelis, L. (2019). Efficiency of online football betting markets. *International Journal of Forecasting*, 35(2), 712–721. https://doi.org/10.1016/j.ijforecast.2018.07.008
- Baker, R. D. y McHale, I. G. (2013). Optimal betting under parameter uncertainty: Improving the Kelly criterion. *Decision Analysis*, 10(3), 189–199. https://doi.org/10.1287/deca.2013.0271
- Cover, T. M. y Thomas, J. A. (2006). *Elements of Information Theory* (2.ª ed.), cap. 6: Gambling and data compression. Wiley.
- Kelly, J. L. (1956). A new interpretation of information rate. *Bell System Technical Journal*, 35(4), 917–926. También en *IRE Transactions on Information Theory*, 2(3), 185–189. https://doi.org/10.1109/TIT.1956.1056803
- Metel, M. R. (2017). Kelly betting on horse races with uncertainty in probability estimates. arXiv:1701.02814. https://arxiv.org/abs/1701.02814
- Smith, J. E. y Winkler, R. L. (2006). The optimizer's curse: Skepticism and postdecision surprise in decision analysis. *Management Science*, 52(3), 311–322. https://doi.org/10.1287/mnsc.1050.0451
- Sullivan, R., Timmermann, A. y White, H. (1999). Data-snooping, technical trading rule performance, and the bootstrap. *Journal of Finance*, 54(5), 1647–1691. https://doi.org/10.1111/0022-1082.00163
- White, H. (2000). A reality check for data snooping. *Econometrica*, 68(5), 1097–1126. https://doi.org/10.1111/1468-0262.00152
