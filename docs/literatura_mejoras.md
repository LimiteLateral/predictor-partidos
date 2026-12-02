# Revisión de literatura para mejorar los modelos (v1.1)

Esta revisión busca ideas para mejorar los tres modelos, dentro y fuera del fútbol: aprendizaje con datos que cambian en el tiempo, modelos de espacio de estados, redes recurrentes con intervalos irregulares, ensambles, calibración, clasificación ordinal, combinación de pronósticos y selección de modelos. Cada idea se clasificó en una de tres categorías:

- **Probada:** se implementó y se evaluó con el estudio de origen móvil (2022/23, 2023/24 y 2024/25) y la regla declarada de antemano (`predictor/amplitud.py`). Entra solo si cumple la regla.
- **Ya incorporada:** el proyecto ya la usa; la literatura respalda la decisión.
- **Trabajo futuro:** prometedora, pero requiere datos que no hay o un costo que no se justifica ahora.

La regla: una alternativa reemplaza a la configuración vigente solo si (1) baja la pérdida media de los tres orígenes, (2) la baja en al menos 2 de los 3 y (3) la mejora no es ruido (Diebold–Mariano unilateral, p < 0,10; en M1, además, más de dos errores estándar del ruido entre semillas). La prueba 2025/26 no se usa para decidir.

## Resumen

| Idea | Fuente | Modelo | Estado | Resultado |
| --- | --- | --- | --- | --- |
| Ventana de 3, 5, 7 o 10 temporadas | Klinkenberg (2004); Gama et al. (2014) | M1, M2, M3 | Probada | M2: se queda en 5. M3: pasa de 3 a 10. M1: pasa de 5 a 10 ponderadas |
| Ponderar por antigüedad (vida media de 3 temporadas) | Klinkenberg (2004); Koren (2009) | M1, M2, M3 | Probada | M1: se adopta (10 ponderadas). M2 y M3: rinde igual que 10 sin ponderar |
| Evaluación con origen móvil | Tashman (2000) | Todos | Adoptada | Reemplaza la elección con una sola temporada |
| Regla contra el sobreajuste en la selección | Cawley y Talbot (2010) | Todos | Adoptada | Evitó adoptar mejoras falsas (pi-ratings) |
| Puntuación escalada por la inversa de Fisher | Creal, Koopman y Lucas (2013) | M2 | Probada | Peor; se descarta |
| Ganancia mayor al inicio de temporada | Glickman (1999), Glicko | M2 | Probada | Peor; se descarta |
| Ensamble profundo de semillas | Lakshminarayanan et al. (2017); Ovadia et al. (2019) | M1 | Probada | Se adopta: −0,0022 de NLL en los 3 orígenes; el modelo final promedia 5 redes |
| Decaimiento de la memoria según el tiempo transcurrido | Che et al. (2018), GRU-D; Baytas et al. (2017), T-LSTM | M1 | Ya incorporada | La proyección por días de M1 es la misma idea |
| Escalamiento de temperatura | Guo et al. (2017) | M1 | Trabajo futuro | M1 entrega λ de Poisson, no logits; su calibración se revisa en el notebook 06 |
| Descomposición ordinal | Frank y Hall (2001) | M3 | Probada | No mejora; se descarta |
| Pi-ratings como variables | Constantinou y Fenton (2013); Hubáček et al. (2019b) | M3 | Probada | Mejoran 2024/25 pero empeoran 2022/23; en promedio, nada. Se descartan |
| Tiros y córners como señal | Wheatcroft (2020) | M2, M3 | Parcial | Los tiros al arco ya están; los córners no vienen en la base procesada |
| Promedio simple de los modelos | Claeskens et al. (2016); Wang et al. (2023) | Fusión | Ya incorporada | Respalda la fusión tardía con pesos iguales |
| Pool lineal transformado con una beta | Ranjan y Gneiting (2010) | Fusión | Trabajo futuro | Requiere varias temporadas de pronósticos fuera de muestra de todos los modelos |
| Ventana adaptativa con detección de cambios | Bifet y Gavaldà (2007), ADWIN | Monitoreo | Trabajo futuro | Alternativa al umbral fijo del monitoreo |
| Entrenar para descorrelacionarse del mercado | Hubáček et al. (2019a); Hubáček y Šír (2023) | Decisión | Trabajo futuro | Ataca el hallazgo de H4: los modelos no aportan información frente al precio |

## 1. Cuántos datos usar cuando el fenómeno cambia

**Deriva de concepto.** Gama et al. (2014) definen la deriva como el cambio, con el tiempo, de la relación entre las variables de entrada y la variable objetivo, y ordenan las respuestas en tres familias: ventanas (usar solo lo reciente), olvido gradual (ponderar por antigüedad) y detección de cambios. El fútbol tiene deriva: la ventaja de local cayó de unos 0,4 goles por partido a fines de la década de 2000 a cerca de 0,3 en los últimos años, y en 2020/21, a puertas cerradas, bajó a 0,15. Esa caída está documentada como un experimento natural (McCarrick et al., 2021; Leitner et al., 2022, revisan 26 estudios).

**Ventana frente a ponderación.** Klinkenberg (2004) compara elegir ejemplos (una ventana) con ponderarlos por antigüedad, y propone ajustar el tamaño de la ventana o los pesos minimizando el error de generalización estimado. Eso es exactamente el estudio de la v1.1: ventanas de 3, 5, 7 y 10 temporadas y una de 10 con peso 0,5^(antigüedad/3).

**Modelar la deriva en vez de descartar datos.** Koren (2009), en el sistema que ganó el premio Netflix, modela explícitamente cómo cambian las preferencias en el tiempo para aprovechar todos los datos y descartar solo lo que el modelo identifica como irrelevante. M2 y M1 siguen esa idea: sus estados (fuerza de ataque y defensa, ventaja de local, memoria de la LSTM) se actualizan partido a partido. Por eso, en ellos, la ventana no decide qué tan "vieja" es la fuerza de un equipo; solo decide con cuántos datos se estiman los parámetros fijos de la dinámica.

**Ventanas adaptativas.** ADWIN (Bifet y Gavaldà, 2007) recalcula el tamaño de la ventana en línea según la tasa de cambio observada, en vez de fijarlo de antemano. Es una alternativa natural al umbral fijo del monitoreo de la app (trabajo futuro).

**Resultado.** El efecto de agregar años depende del modelo. En M2 es nulo (diferencias de milésimas que cambian de signo). En el bosque es claro: 10 temporadas le ganan a 3 en los tres orígenes. En la red, 10 temporadas ponderadas por antigüedad le ganan a 5 en los tres orígenes y por más que el ruido entre semillas. El análisis de si eso es sobreajuste está en el notebook 07: la brecha entre entrenamiento y validación, descontada la dificultad de cada temporada con el mercado, no crece con la ventana. Más datos bajan la varianza; la deriva agrega algo de sesgo, pero es lenta (5 temporadas de hace 6 a 10 años pronostican casi igual que 5 recientes).

## 2. Cómo evaluar y elegir sin engañarse

**Origen móvil.** Tashman (2000) muestra que evaluar desde varios orígenes, re-estimando en cada uno, da comparaciones más eficientes y confiables que un solo corte. La v1.0 elegía la ventana con una sola temporada (2024/25); la v1.1 usa tres.

**Sobreajuste en la selección.** Cawley y Talbot (2010) muestran que el criterio con que se elige un modelo tiene varianza, y que elegir entre muchas opciones con un criterio ruidoso sobreajusta la selección; el efecto puede ser tan grande como las diferencias entre algoritmos. De ahí tres decisiones: exigir que la mejora se repita en al menos 2 de 3 temporadas, pedir una prueba de ruido, y no usar la prueba para decidir. El caso de los pi-ratings lo ilustra: en 2024/25 bajaban el log-loss del bosque en 0,0024, y en 2022/23 lo subían en 0,0044.

**Parada temprana como selección.** Elegir la época con la misma temporada con que luego se reporta el resultado también es seleccionar. En el estudio, M1 entrena hasta la temporada o − 2, elige la época con o − 1 y se evalúa en o.

## 3. M2: Poisson dinámico score-driven

**Escalamiento de la puntuación.** En los modelos score-driven (GAS), el estado se actualiza con la puntuación (la derivada de la log-verosimilitud) escalada por una matriz; Creal, Koopman y Lucas (2013) discuten la identidad, la inversa de la información de Fisher y su raíz. M2 usa la identidad (la puntuación sin escalar). Con la inversa de Fisher, en Poisson el error se divide por λ. Se probó: empeora la NLL media y no cumple la regla.

**Ganancia adaptativa (Glicko).** En Glicko (Glickman, 1999), cada rating tiene una desviación que crece con la inactividad y decrece al jugar: los ratings inciertos se mueven más. El análogo en fútbol es el receso entre temporadas (fichajes, cambios de técnico). Se probó una ganancia κ·(1 + γ·e^(−j/τ)), con j los partidos jugados en la temporada. Las estimaciones de γ y τ son razonables (la ganancia extra se diluye en unos 6 partidos), pero fuera de muestra no mejora.

**Señales más ricas que los goles.** Wheatcroft (2020) muestra que ratings construidos con tiros y tiros al arco predicen mejor que los goles, porque los goles tienen más azar. M2 ya mezcla goles y tiros al arco (w ≈ 0,56). Los córners, que Wheatcroft también usa, no están en la base procesada (trabajo futuro).

## 4. M1: LSTM con memoria por equipo

**Ensambles profundos.** Lakshminarayanan et al. (2017) proponen entrenar varias redes con distintas semillas y promediar sus distribuciones: es simple, paralelizable y mejora la calibración. Ovadia et al. (2019) comparan métodos de incertidumbre bajo cambios de distribución y encuentran que los ensambles son los más robustos, con 5 miembros suficientes. Como el fútbol tiene deriva, el argumento aplica. En el estudio, con 3 semillas por configuración, el ensamble bajó la NLL en 0,0022 nats en los tres orígenes (p < 0,001), y también el log-loss y el RPS. El modelo final promedia 5 redes.

**Intervalos irregulares.** GRU-D (Che et al., 2018) y T-LSTM (Baytas et al., 2017) hacen decaer el estado de la red según el tiempo transcurrido desde la última observación. M1 ya hace eso con su proyección por días, ĥ = h ⊙ exp(−softplus(v)·Δ/30), y la ablación del notebook 04 mide su aporte.

**Calibración.** Guo et al. (2017) muestran que las redes modernas suelen estar mal calibradas y que escalar la temperatura de los logits lo corrige. M1 no produce logits sino tasas de Poisson, y su calibración L–E–V se revisa en el notebook 06; si apareciera un sesgo sistemático, el equivalente sería escalar log λ (trabajo futuro).

## 5. M3: Random Forest

**Clasificación ordinal.** Frank y Hall (2001) convierten un problema ordinal de k clases en k − 1 problemas binarios ("¿supera el umbral?"), lo que permite a cualquier clasificador aprovechar el orden. Con dos bosques, P(no gana la visita) y P(gana el local), el empate es la diferencia. Se probó: no mejora.

**Pi-ratings.** Constantinou y Fenton (2013) proponen ratings separados de local y de visita, actualizados con la diferencia de goles con rendimientos decrecientes, y reportan que superan al Elo. En el Soccer Prediction Challenge 2017, el equipo ganador usó pi-ratings como variables de un modelo de árboles potenciados (Hubáček et al., 2019b), y Berrar et al. (2019) también concluyen que las variables de rating construidas con conocimiento del dominio importan más que el algoritmo. Se probaron con los parámetros del artículo original, sin ajustarlos. En los datos del proyecto, la diferencia de pi-ratings se correlaciona con la diferencia de goles casi igual que la diferencia de Elo (0,45 en ambos casos), y no mejoran al bosque.

**Más datos.** El hallazgo más útil para el bosque no vino de una técnica nueva sino de la cantidad de datos: con hojas de al menos 200 partidos, 3 temporadas dan árboles muy gruesos, y 10 temporadas bajan el log-loss medio en 0,0038.

## 6. Combinación y decisión

**El acertijo de la combinación.** Es un hecho repetido que el promedio simple de pronósticos suele ganarle a combinaciones con pesos "óptimos" estimados (Wang et al., 2023, lo revisan en 50 años de literatura). Claeskens et al. (2016) lo explican: estimar los pesos agrega varianza y sesgo, y no hay garantía de que la combinación estimada supere a la de pesos iguales. Esto respalda la fusión tardía del proyecto con pesos iguales.

**Pool lineal y calibración.** Ranjan y Gneiting (2010) demuestran que cualquier promedio no trivial de dos o más pronósticos calibrados y distintos queda descalibrado y pierde nitidez, y proponen transformar el promedio con una beta. Ajustarla exige varias temporadas de pronósticos fuera de muestra de todos los modelos; con el estudio de origen móvil ya existen para 2022/23 a 2024/25, así que es un paso natural siguiente.

**Descorrelacionarse del mercado.** El hallazgo central del proyecto (H4) es que ningún modelo aporta información más allá del precio. Hubáček et al. (2019a) y Hubáček y Šír (2023) muestran que un modelo peor en métricas estándar puede ganar dinero si se entrena para diferir del mercado donde el mercado se equivoca, agregando a la pérdida un término que penaliza la correlación con las probabilidades implícitas en las cuotas. Es la vía más prometedora para la capa de decisión (trabajo futuro).

## Referencias

- Baytas, I. M., Xiao, C., Zhang, X., Wang, F., Jain, A. K. y Zhou, J. (2017). Patient subtyping via time-aware LSTM networks. *KDD 2017*.
- Berrar, D., Lopes, P. y Dubitzky, W. (2019). Incorporating domain knowledge in machine learning for soccer outcome prediction. *Machine Learning*, 108(1). https://doi.org/10.1007/s10994-018-5747-8
- Bifet, A. y Gavaldà, R. (2007). Learning from time-changing data with adaptive windowing. *SIAM International Conference on Data Mining*, 443–448. https://doi.org/10.1137/1.9781611972771.42
- Cawley, G. C. y Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in performance evaluation. *Journal of Machine Learning Research*, 11, 2079–2107. https://jmlr.org/papers/v11/cawley10a.html
- Che, Z., Purushotham, S., Cho, K., Sontag, D. y Liu, Y. (2018). Recurrent neural networks for multivariate time series with missing values. *Scientific Reports*, 8, 6085. https://doi.org/10.1038/s41598-018-24271-9
- Claeskens, G., Magnus, J. R., Vasnev, A. L. y Wang, W. (2016). The forecast combination puzzle: A simple theoretical explanation. *International Journal of Forecasting*, 32(3), 754–762. https://doi.org/10.1016/j.ijforecast.2015.12.005
- Constantinou, A. C. y Fenton, N. E. (2013). Determining the level of ability of football teams by dynamic ratings based on the relative discrepancies in scores between adversaries. *Journal of Quantitative Analysis in Sports*, 9(1), 37–50. https://doi.org/10.1515/jqas-2012-0036
- Creal, D., Koopman, S. J. y Lucas, A. (2013). Generalized autoregressive score models with applications. *Journal of Applied Econometrics*, 28(5), 777–795.
- Frank, E. y Hall, M. (2001). A simple approach to ordinal classification. *ECML 2001*, LNAI 2167, 145–156. https://doi.org/10.1007/3-540-44795-4_13
- Gama, J., Žliobaitė, I., Bifet, A., Pechenizkiy, M. y Bouchachia, A. (2014). A survey on concept drift adaptation. *ACM Computing Surveys*, 46(4), 44. https://doi.org/10.1145/2523813
- Glickman, M. E. (1999). Parameter estimation in large dynamic paired comparison experiments. *Journal of the Royal Statistical Society, Series C*, 48(3), 377–394. Descripción del sistema: http://www.glicko.net/glicko/glicko.pdf
- Guo, C., Pleiss, G., Sun, Y. y Weinberger, K. Q. (2017). On calibration of modern neural networks. *ICML 2017*, PMLR 70, 1321–1330. https://proceedings.mlr.press/v70/guo17a.html
- Hubáček, O., Šourek, G. y Železný, F. (2019a). Exploiting sports-betting market using machine learning. *International Journal of Forecasting*, 35(2), 783–796. https://doi.org/10.1016/j.ijforecast.2019.01.001
- Hubáček, O., Šourek, G. y Železný, F. (2019b). Learning to predict soccer results from relational data with gradient boosted trees. *Machine Learning*, 108(1), 29–47. https://doi.org/10.1007/s10994-018-5704-6
- Hubáček, O. y Šír, G. (2023). Beating the market with a bad predictive model. *International Journal of Forecasting*, 39(2), 691–719. https://econpapers.repec.org/RePEc:eee:intfor:v:39:y:2023:i:2:p:691-719
- Klinkenberg, R. (2004). Learning drifting concepts: Example selection vs. example weighting. *Intelligent Data Analysis*, 8(3), 281–300.
- Koopman, S. J. y Lit, R. (2019). Forecasting football match results in national league competitions using score-driven time series models. *International Journal of Forecasting*, 35(2), 797–809.
- Koren, Y. (2009). Collaborative filtering with temporal dynamics. *KDD 2009*, 447–456. https://doi.org/10.1145/1557019.1557072
- Lakshminarayanan, B., Pritzel, A. y Blundell, C. (2017). Simple and scalable predictive uncertainty estimation using deep ensembles. *NeurIPS 2017*. https://arxiv.org/abs/1612.01474
- Leitner, M. C., Daumann, F., Follert, F. y Richlan, F. (2022). The cauldron has cooled down: a systematic literature review on home advantage in football during the COVID-19 pandemic. *Management Review Quarterly*. https://doi.org/10.1007/s11301-021-00254-5
- McCarrick, D., Bilalic, M., Neave, N. y Wolfson, S. (2021). Home advantage during the COVID-19 pandemic: Analyses of European football leagues. *Psychology of Sport and Exercise*. https://pmc.ncbi.nlm.nih.gov/articles/PMC8422080
- Ovadia, Y., Fertig, E., Ren, J., Nado, Z., Sculley, D., Nowozin, S., Dillon, J., Lakshminarayanan, B. y Snoek, J. (2019). Can you trust your model's uncertainty? Evaluating predictive uncertainty under dataset shift. *NeurIPS 2019*. https://arxiv.org/abs/1906.02530
- Ranjan, R. y Gneiting, T. (2010). Combining probability forecasts. *Journal of the Royal Statistical Society, Series B*, 72(1), 71–91. https://doi.org/10.1111/j.1467-9868.2009.00726.x
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: an analysis and review. *International Journal of Forecasting*, 16(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Wang, X., Hyndman, R. J., Li, F. y Kang, Y. (2023). Forecast combinations: An over 50-year review. *International Journal of Forecasting*, 39(4), 1518–1547. https://arxiv.org/abs/2205.04216
- Wheatcroft, E. (2020). A profitable model for predicting the over/under market in football. *International Journal of Forecasting*, 36(3), 916–932. https://doi.org/10.1016/j.ijforecast.2019.11.001
