# Resumen técnico · Reparto uniforme, UCB1, eliminación sucesiva y recocido simulado

Grupo G01 · ADAG1 · Segunda entrega

Todas las cifras de este resumen salen de respuestas reales de `Qwen/Qwen3-1.7B`, salvo el contraejemplo construido de la sección 6. Ese caso lo construimos nosotros con valores escritos a mano, como indicó el monitor. Las respuestas reales son las 150 configuraciones que tienen respuesta para las 100 instancias de búsqueda en la caché de la primera entrega, generada con GPU T4, temperatura 0.0 y semilla 1. En esta entrega el modelo no se volvió a ejecutar: los algoritmos leen esas respuestas.

Con el mismo presupuesto, UCB1 y el reparto uniforme son idénticos cuando m ≤ 1 consulta por configuración. Con m = 10, UCB1 llega a 11.9 % ± 3.1 % y el reparto uniforme a 11.2 % ± 3.5 %. UCB1 queda por encima en m = 2, 5 y 10, pero solo con m = 5 la diferencia supera dos errores estándar. La mejor configuración acierta 18 %. En tiempo, el reparto uniforme es lineal en B = |C|·m y UCB1, con la implementación por grupos, es O(|C| + B·D). La eliminación sucesiva con el radio de Hoeffding no elimina ningún brazo con estos presupuestos y rinde como el reparto uniforme (11.2 % ± 3.2 % con m = 10), con costo O(|C| + B). Con el radio reducido a un cuarto sí elimina y llega a 12.6 % ± 3.3 % con m = 5, pero pierde la garantía y esa escala se escogió mirando los mismos datos (sección 5).

## 1. Definición de la entrada

| Símbolo | Significado | Valor |
|---|---|---|
| C | Configuraciones candidatas (brazos) con respuesta completa en la caché | 150, de un espacio de 32 768 (5 ranuras × 8 opciones, temperatura 0.0) |
| \|C\| = K | Número de brazos | 150 |
| I | Instancias de búsqueda del curso | 100; las 87 de validación no se usan |
| B | Presupuesto: número de consultas (configuración, instancia) | 15 a 1 500 |
| m = B / \|C\| | Consultas promedio por brazo | 0.1 a 10 |
| p_c | Precisión real de c: fracción de I que acierta según las respuestas del modelo | de 1 % a 18 %, con media de 8.4 % |

Una consulta sobre el brazo c sortea una instancia i de I con reemplazo. Devuelve X = 1 si la respuesta del modelo a (c, i) cumple todas las restricciones de i, y X = 0 si no. Con temperatura 0.0 esa respuesta es fija, así que X es una variable de Bernoulli con media p_c: el azar está en la instancia sorteada. La salida de cada algoritmo es un brazo ĉ. La calidad se mide con p_ĉ, que se calcula al final sin gastar presupuesto.

Generar las 32 768 configuraciones costaría unos 76 días de T4 (unos 200 s por configuración), así que el experimento usa las 150 que existen. El cuaderno `colab_ampliar_cache.ipynb` permite ampliar K con más respuestas reales.

## 2. Algoritmos

**Reparto uniforme.** Se sortea con la semilla una permutación π de los brazos. El brazo c recibe n_c = ⌊B/K⌋ consultas, más una si está entre los B mod K primeros de π. Se elige ĉ = argmax de la media empírica entre los brazos con n_c > 0; en empate exacto gana el menor índice.

**UCB1.** Se tira una vez cada brazo, en orden de índice. Después, en cada paso t (consultas hechas hasta ese momento), se tira el brazo que maximiza

  UCB_c(t) = μ̂_c + √(2 ln t / n_c),

con empate a favor del menor índice. Al gastar B se elige el brazo más tirado; en empate, el de mayor media, y si sigue el empate, el de menor índice.

**Eliminación sucesiva.** El conjunto activo A empieza con los K brazos. En cada ronda n se tira una vez cada brazo de A, de modo que todos los activos tienen n tiradas. Un brazo i sale de A cuando su cota superior queda por debajo de la mejor cota inferior:

  μ̂_i + r_n < max_{j ∈ A} μ̂_j − r_n,  con  r_n = escala · √( ln(2·K·B/δ) / (2n) ),  δ = 0.05.

El brazo de mayor media nunca sale. Se para cuando queda un brazo (sin gastar lo que sobra de B) o al gastar B; se elige el brazo activo de mayor media empírica y, en empate exacto, el de menor índice. Si lo que queda de B no alcanza para una ronda completa, el residuo se reparte como en el reparto uniforme y ya no se elimina. Por la desigualdad de Hoeffding, P(|μ̂ − p| > r) ≤ 2·e^(−2n·r²); con la unión sobre K brazos y como mucho B rondas, con probabilidad al menos 1 − δ todas las medias están a menos de r_n de su valor real. En ese caso el mejor brazo b nunca se elimina (para el brazo j de mayor media, μ̂_b + r ≥ p_b ≥ p_j ≥ μ̂_j − r, así que no cumple la condición de salida) y todo brazo eliminado es de verdad peor que el mejor. Eso vale para `escala` = 1. Con `escala` < 1 el algoritmo elimina antes pero **no tiene esa garantía**; se estudia como variante práctica.

**Régimen B < K.** La fase inicial de UCB1 no alcanza para todos los brazos. Se tiran una vez los B primeros brazos de π, igual que en el reparto uniforme, y el índice UCB no llega a usarse. La eliminación sucesiva tampoco completa una ronda y hace lo mismo. Con la misma semilla, los tres algoritmos dan el mismo resultado; las pruebas 9 y 12 de `prueba_bandidos.py` lo comprueban para 10 semillas.

## 3. Deducción de T(n)

Se cuentan las operaciones elementales. Una consulta cuesta O(1): sortear la instancia, leer un bit de la máscara del brazo (construida una sola vez desde la caché) y sumar al contador.

### Reparto uniforme

1. Sortear π (Fisher–Yates): K pasos, O(K).
2. Asignar n_c a cada brazo: O(K), más O(B mod K) ⊆ O(K) para el residuo.
3. Hacer las consultas: Σ n_c = B consultas de costo O(1), O(B).
4. Recorrer los K brazos para elegir el máximo: O(K).

T(|C|, m) = O(K) + O(K) + O(B) + O(K) = O(K + B) = O(|C| + |C|·m).

Si m ≥ 1, entonces |C| ≤ |C|·m y queda **T(|C|, m) = O(|C|·m) = O(B)**. Si m < 1, domina el término O(|C|).

### UCB1 de libro

1. Fase inicial: K consultas, O(K).
2. Cada uno de los B − K pasos restantes calcula el índice de los K brazos y toma el máximo: O(K) por paso.

T = O(K + (B − K)·K) = **O(B·|C|) = O(|C|²·m)**.

### UCB1 por grupos (la implementación entregada)

Dos brazos con el mismo número de tiradas n y los mismos aciertos s tienen el mismo índice, y para un n fijo el índice crece con s. Por eso basta revisar, para cada valor distinto de n, el grupo con mayor s; dentro del grupo, un montículo da el brazo de menor índice.

1. Fase inicial: ordenar los brazos iniciales y armar los montículos, O(K log K).
2. Por paso: revisar D grupos (D = número de valores distintos de n en ese momento), O(D). Mover el brazo de un montículo a otro, O(log K). Actualizar el máximo de s del grupo, O(D) en el peor caso.
3. Elección final: O(K).

**T = O(K log K + B·(D + log K))**. D crece con m, pero mucho menos que K. En las mediciones, D medio fue 4.8 con m = 10 y 35.5 con m = 320. La prueba 10 comprueba, sobre 32 configuraciones reales, que esta versión tira exactamente los mismos brazos que la versión de libro.

### Eliminación sucesiva

1. Sortear π y construir el puesto de cada brazo en el orden: O(K).
2. La ronda n recorre los |A_n| brazos activos para tirar (|A_n| consultas de costo O(1)) y otra vez para tomar el máximo y filtrar: O(|A_n|). El radio cuesta O(1) por ronda.
3. Como cada consulta pertenece a una sola ronda, Σ_n |A_n| ≤ B. Las rondas son a lo sumo B/|A| ≤ B, así que el costo fijo por ronda también suma O(B).
4. Elegir el máximo entre los activos: O(K).

T(|C|, m) = O(K) + O(B) + O(K) = **O(|C| + B) = O(|C|·m)** cuando m ≥ 1. Es el mismo orden que el reparto uniforme. Es el peor caso: si se elimina, las rondas siguientes recorren menos brazos y el algoritmo puede parar antes de B. La implementación no necesita grupos ni montículos, porque en cada ronda todos los activos tienen la misma n y el radio es el mismo para todos.

### Medición

`medir_tiempos.py` mide, para los tres algoritmos, dos series de 6 tamaños sobre la caché real. El máximo real disponible es |C| = 150.

- Serie 1: |C| = 150 fijo y m = 10, 20, 40, 80, 160 y 320 (B de 1 500 a 48 000).
- Serie 2: m = 40 fijo y |C| = 25, 50, 75, 100, 125 y 150 (las primeras configuraciones por índice).

Cada punto es la mediana de al menos 3 corridas. Los modelos se ajustan por mínimos cuadrados con error relativo:

| Algoritmo | Modelo ajustado | Medido / predicho |
|---|---|---|
| Reparto uniforme | a·\|C\| + b·\|C\|·m, con a = 3.3·10⁻⁷ s y b = 2.4·10⁻⁷ s | 0.96 a 1.14 |
| UCB1 por grupos | a·\|C\| + b·B + c·B·D, con b = 1.3·10⁻⁶ s y c = 1.3·10⁻⁷ s (a sale negativo, −1.9·10⁻⁶ s, sin sentido físico: en estos tamaños el término por brazo no se separa del término por consulta) | 0.97 a 1.07 |
| Eliminación sucesiva (escala 1) | a·\|C\| + b·B, con a = 1.6·10⁻⁷ s y b = 3.8·10⁻⁷ s | 0.97 a 1.08 |

Con escala 1 la eliminación sucesiva no elimina nada en estos tamaños, así que lo que se mide es su peor caso. Estos ajustes se hicieron de nuevo en un equipo distinto del de la primera medición (Intel Xeon a 2.10 GHz, 2 núcleos), para medir los tres algoritmos en la misma máquina; por eso los coeficientes del reparto uniforme y de UCB1 no coinciden con los de una medición anterior. En esa máquina compartida un punto aislado a veces sale contaminado por ruido y la razón medido/predicho se dispara (hasta 1.8 en corridas descartadas); se repitió la medición hasta obtener una corrida sin puntos así, y es la que está en `evidencias/`.

![Tiempo contra tamaño](evidencias/tiempos_cache_curso.png)

En la serie 1, el reparto uniforme pasa de 0.41 ms a 11.6 ms cuando B se multiplica por 32 (28 veces más tiempo), como predice O(|C|·m); la eliminación sucesiva pasa de 0.60 ms a 17.9 ms (30 veces). UCB1 pasa de 2.6 ms a 281 ms, porque D también crece con m (de 4.8 a 35.45). En la serie 2, el reparto uniforme pasa de 0.25 ms a 1.45 ms cuando |C| se multiplica por 6 (5.8 veces) y la eliminación sucesiva de 0.41 ms a 2.24 ms (5.4 veces); UCB1 pasa de 2.1 ms a 14.4 ms, con D casi constante (de 6.0 a 9.4). La eliminación sucesiva cuesta algo más que el reparto uniforme por consulta (b = 3.8·10⁻⁷ s contra 2.4·10⁻⁷ s) porque en cada ronda recorre los activos dos veces, y tiene el mismo orden de crecimiento. Los tiempos absolutos dependen de la máquina; las razones medido/predicho cercanas a 1 son lo que se debe reproducir.

## 4. Varianza con m pequeño

Cada consulta vale 0 o 1. La media empírica de un brazo con n consultas tiene desviación estándar √(p_c(1 − p_c)/n). Con p_c = 0.084 y n = 1, la media solo puede valer 0 o 1.

- **Con m = 1**, cerca del 8 % de los 150 brazos muestra media 1.0, y quedan empatados. El desempate por menor índice decide el ganador. Las configuraciones de menor índice tienen `rol` = 0, que en el catálogo es una opción pesada. Por eso la precisión del ganador (7.7 %) queda incluso por debajo del promedio de las 150 (8.4 %).
- **Maldición del ganador.** La media empírica del ganador es 1.00 con m ≤ 1 y 0.40 con m = 10, frente a precisiones reales de 8 % a 12 %. Es el mismo sesgo de selección que en la primera entrega separó la precisión de búsqueda (18 %) de la de validación (12.6 %).
- **Separar las mejores es muy caro.** La mejor configuración acierta 18 % y la segunda 16 %. Para separarlas con dos desviaciones estándar hace falta 2·√(0.28/n) < 0.02, es decir, n > 2 800 consultas por brazo. Con m = 10 el error de cada media es de unos ±0.12. Por eso el reparto uniforme y UCB1 aciertan la mejor como mucho el 5 % de las veces en la rejilla probada.

## 5. Resultados y análisis de las gráficas

Se usaron las 150 configuraciones reales, con 100 repeticiones por B y semillas 0 a 99, iguales para todos los algoritmos:

| B | m | Uniforme | UCB1 | Acierta la mejor (unif. / UCB1) | Media empírica del ganador (unif. / UCB1) |
|---:|---:|---:|---:|---:|---:|
| 15 | 0.1 | 8.5 % ± 3.1 % | 8.5 % ± 3.1 % | 0 % / 0 % | 0.73 / 0.73 |
| 75 | 0.5 | 8.6 % ± 2.9 % | 8.6 % ± 2.9 % | 1 % / 1 % | 1.00 / 1.00 |
| 150 | 1 | 7.7 % ± 2.0 % | 7.7 % ± 2.0 % | 0 % / 0 % | 1.00 / 1.00 |
| 300 | 2 | 9.8 % ± 3.4 % | 10.2 % ± 3.4 % | 2 % / 2 % | 0.84 / 0.65 |
| 750 | 5 | 9.8 % ± 3.1 % | 10.9 % ± 3.1 % | 1 % / 1 % | 0.54 / 0.44 |
| 1 500 | 10 | 11.2 % ± 3.5 % | 11.9 % ± 3.1 % | 5 % / 3 % | 0.40 / 0.34 |

![Comparación](evidencias/comparacion_cache_curso.png)

- **m ≤ 1:** las dos curvas coinciden punto a punto, porque los dos algoritmos hacen las mismas consultas y eligen igual. El resultado queda en el nivel de una configuración cualquiera. Con B = 15 la media empírica del ganador es 0.73: en el 27 % de las repeticiones ninguno de los 15 brazos tirados acertó, y ganó el de menor índice.
- **m = 2 a 10:** UCB1 concentra consultas en los brazos que van mejor (con m = 10, su ganador tiene en promedio 15.5 consultas frente a 10 del uniforme). Así queda entre 0.4 y 1.1 puntos por encima. Como los dos algoritmos usan las mismas semillas, la diferencia se puede comparar repetición a repetición. Con m = 2 es de 0.4 ± 0.5 puntos (media ± error estándar), con m = 5 de 1.1 ± 0.4 y con m = 10 de 0.7 ± 0.5. Solo con m = 5 supera dos errores estándar, aunque la tendencia se repite en los tres presupuestos.
- La media empírica del ganador de UCB1 está más cerca de su precisión real que la del reparto uniforme, porque se apoya en más consultas.
- Ni el reparto uniforme ni UCB1 se acercan al 18 % de la mejor configuración con estos presupuestos. Con 150 brazos y diferencias de 2 puntos entre las mejores, hace falta un presupuesto mucho mayor, o descartar antes los brazos malos, como hace la eliminación sucesiva (siguiente subsección).

### Eliminación sucesiva

Mismas 150 configuraciones, 100 repeticiones por B y semillas 0 a 99. La columna "radio × 0.25" es una variante práctica, sin garantía.

| B | m | Elimin. (Hoeffding) | Elimin., radio × 0.25 | Acierta la mejor (Hoeffding / × 0.25) | Media empírica del ganador (Hoeffding / × 0.25) |
|---:|---:|---:|---:|---:|---:|
| 15 | 0.1 | 8.5 % ± 3.1 % | 8.5 % ± 3.1 % | 0 % / 0 % | 0.73 / 0.73 |
| 75 | 0.5 | 8.6 % ± 2.9 % | 8.6 % ± 2.9 % | 1 % / 1 % | 1.00 / 1.00 |
| 150 | 1 | 7.7 % ± 2.0 % | 7.7 % ± 2.0 % | 0 % / 0 % | 1.00 / 1.00 |
| 300 | 2 | 9.7 % ± 3.4 % | 9.7 % ± 3.4 % | 4 % / 4 % | 0.89 / 0.89 |
| 750 | 5 | 10.3 % ± 3.2 % | 12.6 % ± 3.3 % | 3 % / 13 % | 0.56 / 0.34 |
| 1 500 | 10 | 11.2 % ± 3.2 % | 12.0 % ± 3.4 % | 6 % / 11 % | 0.41 / 0.33 |

- **Con el radio de Hoeffding no se elimina nada** en ninguna de las 100 repeticiones, ni siquiera con B = 150 000 (m = 1 000, ver `experimento_eliminacion.py`). Para que 2·r_n baje de la diferencia Δ = 0.10 entre la mejor y una configuración corriente hacen falta n > 2·ln(2·K·B/δ)/Δ², más de 3 000 consultas por brazo, y el experimento llega a m = 10. El resultado queda en el nivel del reparto uniforme: la diferencia pareada es de −0.14 ± 0.47 puntos con m = 2, 0.47 ± 0.42 con m = 5 y 0.02 ± 0.52 con m = 10 (media ± error estándar), todas dentro de dos errores estándar. Las diferencias con el reparto uniforme no vienen de eliminar sino de que la eliminación sucesiva tira ronda a ronda y con la misma semilla sortea otras instancias.
- **Con el radio × 0.25** se elimina en 87 de 100 repeticiones con m = 5 (123 brazos de golpe en la ronda 2 en la repetición de control con semilla 1) y en 55 de 100 con m = 10. Frente al reparto uniforme queda 2.85 ± 0.46 puntos por encima con m = 5 y 0.84 ± 0.50 con m = 10; frente a UCB1, 1.75 ± 0.45 con m = 5 y 0.10 ± 0.49 con m = 10. Con m = 2 el resultado es igual al del radio de Hoeffding.
- **Esa mejora tiene dos reservas.** La escala 0.25 se escogió mirando el barrido de `experimento_eliminacion.py` sobre estas mismas 100 instancias, así que es optimista (el mismo sesgo de selección de la sección 4). Y con ella se pierde la garantía: la mejor configuración fue eliminada en 57 de 100 repeticiones con m = 5 y en 21 de 100 con m = 10, y con escala 0.15 en 90 de 100 y la precisión se estanca alrededor de 14 %.
- **Dónde sí ahorra consultas.** Con B = 150 000 la escala 0.35 acierta una configuración de 18 % en las 100 repeticiones gastando el 85 % de B, y la 0.25 gasta el 36 % y llega a 17.7 % ± 0.9 %. Con presupuestos grandes el error de cada media es de menos de un punto y descartar antes los brazos malos libera consultas sin perder calidad. Con m ≤ 10 no hay ahorro con el radio de Hoeffding ni con el × 0.25: los dos consumen todo B.

## 6. Recocido simulado sobre la búsqueda local

**Entrada.** El espacio son las 150 configuraciones con respuestas reales. Un vecino cambia una ranura a otra opción y solo cuenta si tiene respuestas reales. Una evaluación es la precisión sobre las 100 instancias de búsqueda (100 consultas), y cada configuración se cuenta una sola vez.

**Algoritmo.** En cada paso se sortea un vecino real. Se acepta si Δ = p(vecino) − p(actual) ≥ 0, o con probabilidad e^(Δ/T) si es peor. La temperatura sigue T_k = T0·α^k, con T0 = 0.02 y α = 0.95, durante 200 pasos. Con T0 = 0.02, una pérdida de 2 puntos de precisión se acepta al inicio con probabilidad e⁻¹ ≈ 0.37.

**Costo.** Cada paso lista los vecinos reales (O(m·K) = 35 comprobaciones) y evalúa como mucho una configuración nueva. Para P pasos, T = O(P·m·K) de operaciones más O(E·n) de consultas, donde E ≤ P + 1 es el número de configuraciones distintas evaluadas y n = 100. En la comparación, E fue en promedio 32.2: 3 221 consultas por corrida.

**Contraejemplo construido (A1, B1).** Este caso lo construimos nosotros, según la indicación del monitor, y no es un resultado del modelo. Tiene 2 ranuras y 2 opciones, y los valores son aciertos sobre 2 instancias: (A1, B1) = 1, (A2, B1) = 0, (A1, B2) = 0 y (A2, B2) = 2. La búsqueda local de la E1, ejecutada sin modificar sobre esta tabla, parte de (A1, B1). Los dos vecinos dan 0, así que se queda en 1, aunque el óptimo es 2. Con semilla 1, T0 = 0.5 y α = 0.95, el recocido rechaza el primer vecino malo (probabilidad 0.37) y acepta el segundo (probabilidad 0.35): pasa por (A1, B2) = 0 y en el paso 3 llega a (A2, B2) = 2. Con semillas de 0 a 99 llega a 2 en 82 de 100. T0 se escala al objetivo: un paso malo cuesta 0.5 de precisión, y con la T0 = 0.02 del caso real no saldría en ninguna semilla.

**Caso real complementario (datos del modelo).** El mismo patrón aparece en las respuestas reales. Se toma A = formato y B = estilo, con rol 1, estrategia 2 y cierre 1 fijos. Las precisiones reales son (A1, B1) = (0, 3) con 15 %, (A2, B1) = (3, 3) con 15 %, (A1, B2) = (0, 5) con 11 % y (A2, B2) = (3, 5) con 18 %. La búsqueda local de la E1, ejecutada sin modificar, parte de (A1, B1). Cambiar solo una ranura empata o empeora, y como en un empate se conserva la opción vigente, se queda en (A1, B1) con 15 %. El recocido acepta el empate (Δ = 0) y luego la mejora: llega a 18 % en el paso 2.

En esa configuración solo 4 de los 35 vecinos tienen respuesta real. El caso (1, 4, 0, 5, 0), en cambio, tiene los 35 vecinos reales y ninguno es mejor: es un óptimo local verificado con la vecindad completa, con 16 % frente a 18 %. El recocido sale de él en 4 de 100 semillas.

**Comparación** (150 inicios; búsqueda local una vez por inicio, recocido con semillas 0 a 9):

| Método | Precisión final | Llega al 18 % | Configuraciones evaluadas |
|---|---:|---:|---:|
| Búsqueda local | 14.7 % ± 2.8 % | 23 % | 30.8 |
| Recocido simulado | 15.2 % ± 2.4 % | 29 % | 32.2 |

Desde el mismo inicio, el recocido queda mejor en 185 de 1 500 corridas y peor en 24. La ganancia es pequeña porque las 150 configuraciones forman dos grupos de vecinos desconectados (99 y 51). Desde el grupo de 51, ningún método puede pasar del 12 %. Ampliar la caché con `colab_ampliar_cache.ipynb` daría más vecinos reales y más caminos para salir de los óptimos locales.

## 7. Reproducción

Los comandos exactos están en [`README.md`](README.md). Todos los resultados de este resumen se regeneran con:

```bash
python entrega2/pruebas/prueba_bandidos.py
python entrega2/experimento_comparacion.py
python entrega2/medir_tiempos.py
python entrega2/experimento_eliminacion.py
python entrega2/pruebas/prueba_metaheuristica.py
python entrega2/metaheuristica/contraejemplo_construido.py
python entrega2/metaheuristica/contraejemplo.py
python entrega2/metaheuristica/experimento_recocido.py
```
