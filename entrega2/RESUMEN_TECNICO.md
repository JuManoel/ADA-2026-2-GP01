# Resumen técnico · Reparto uniforme y UCB1

Grupo G01 · ADAG1 · Segunda entrega

Con el mismo presupuesto, UCB1 supera al reparto uniforme solo cuando cada configuración recibe varias consultas. Con m ≤ 1 consulta promedio por brazo los dos algoritmos hacen exactamente lo mismo, y con m = 2 son equivalentes. Con m = 10, en el oráculo sintético, UCB1 llega a 27.1 % ± 6.8 % y el reparto uniforme a 21.9 % ± 7.1 %; la mejor configuración posible acierta 40 %. En tiempo, el reparto uniforme es lineal en B = |C|·m y UCB1, con la implementación por grupos, es O(|C| + B·D).

## 1. Definición de la entrada

| Símbolo | Significado | Valor |
|---|---|---|
| C | Conjunto de configuraciones candidatas (brazos) | 5 ranuras × 8 opciones, temperatura 0.0 |
| \|C\| = K | Número de brazos | 32 768 (oráculo sintético); 150 (oráculo de caché) |
| I | Instancias de búsqueda | 100; las 87 de validación no se usan |
| B | Presupuesto: número de consultas (configuración, instancia) | 3 276 a 327 680 |
| m = B / \|C\| | Consultas promedio por brazo | 0.1 a 10 |
| p_c | Precisión real de c: fracción de I que acierta | entre 0 y 0.40 (sintético) |

Una consulta sobre el brazo c sortea una instancia i de I con reemplazo y devuelve X = 1 si la respuesta cumple todas las restricciones de i, y X = 0 si no. Con temperatura 0.0 la respuesta a cada par (c, i) es fija, así que X es una variable de Bernoulli con media p_c: el azar viene de la instancia sorteada. La salida de los dos algoritmos es un brazo ĉ. La calidad se mide con p_ĉ, que se calcula al final sin gastar presupuesto.

## 2. Algoritmos

**Reparto uniforme.** Se sortea con la semilla una permutación π de los brazos. El brazo c recibe n_c = ⌊B/K⌋ consultas, más una si está entre los B mod K primeros de π. Se elige ĉ = argmax de la media empírica entre los brazos con n_c > 0; en empate exacto gana el menor índice.

**UCB1.** Primero se tira una vez cada brazo, en orden de índice. Después, en cada paso t (consultas hechas hasta ese momento), se tira el brazo que maximiza

  UCB_c(t) = μ̂_c + √(2 ln t / n_c),

con empate a favor del menor índice. Al gastar B se elige el brazo más tirado; empate, mayor media; empate, menor índice.

**Régimen B < K.** La fase inicial de UCB1 no alcanza: se tiran una vez los B primeros brazos de π, igual que en el reparto uniforme, y el índice UCB no llega a usarse. Con la misma semilla los dos algoritmos dan el mismo resultado; la prueba 9 de `prueba_bandidos.py` lo comprueba para 10 semillas.

## 3. Deducción de T(n)

Se cuentan las operaciones elementales. Una consulta cuesta O(1): sortear la instancia, leer un bit de la máscara precalculada del brazo y sumar al contador.

### Reparto uniforme

1. Sortear π (Fisher–Yates): K pasos, O(K).
2. Asignar n_c a cada brazo: O(K) para la parte común y O(B mod K) ⊆ O(K) para el residuo.
3. Hacer las consultas: Σ n_c = B consultas de costo O(1), O(B).
4. Recorrer los K brazos para elegir el máximo: O(K).

T(|C|, m) = O(K) + O(K) + O(B) + O(K) = O(K + B) = O(|C| + |C|·m).

Si m ≥ 1, |C| ≤ |C|·m y queda **T(|C|, m) = O(|C|·m) = O(B)**. Si m < 1 domina el término O(|C|): sortear y recorrer los brazos cuesta más que las B consultas.

### UCB1 de libro

1. Fase inicial: K consultas, O(K).
2. Cada uno de los B − K pasos restantes calcula el índice de los K brazos y toma el máximo: O(K) por paso.

T = O(K + (B − K)·K) = **O(B·|C|) = O(|C|²·m)**. Con |C| = 32 768 y m = 10 serían unos 10¹⁰ cálculos de índice por repetición, inviable para 100 repeticiones.

### UCB1 por grupos (la implementación entregada)

Dos brazos con el mismo número de tiradas n y los mismos aciertos s tienen el mismo índice. Además, para un n fijo, el índice crece con s. Por eso basta revisar, para cada valor distinto de n, el grupo con mayor s. Dentro de un grupo, un montículo da el brazo de menor índice.

1. Fase inicial: ordenar los B ∧ K brazos iniciales y armar los montículos, O(K log K).
2. Por paso: revisar D grupos (D = número de valores distintos de n en ese momento), O(D). Sacar el brazo de su montículo y meterlo en el siguiente, O(log K). Actualizar el máximo de s del grupo, O(D) en el peor caso.
3. Elección final: O(K).

**T = O(K log K + B·(D + log K))**. D crece con m, pero mucho menos que K. En las mediciones, D medio fue 2.0 con m = 2, 5.4 con m = 8 y 17.9 con m = 32. La prueba 10 comprueba que esta versión tira exactamente los mismos brazos que la versión de libro.

### Medición

`medir_tiempos.py` mide dos series de 6 tamaños con el oráculo sintético. La primera fija |C| = 32 768 y usa m = 1 a 32 (B hasta 1 048 576). La segunda fija m = 8 y usa |C| = 3⁵ a 8⁵. Cada punto es la mediana de al menos 3 corridas. Los modelos se ajustan por mínimos cuadrados con error relativo:

| Algoritmo | Modelo ajustado | Medido / predicho |
|---|---|---|
| Reparto uniforme | a·\|C\| + b·\|C\|·m, con a = 2.6·10⁻⁷ s y b = 1.8·10⁻⁷ s | 0.95 a 1.04 |
| UCB1 por grupos | a·\|C\| + b·B + c·B·D, con b = 8.2·10⁻⁷ s y c = 1.2·10⁻⁷ s (a sale ligeramente negativo, es decir, indistinguible de 0) | 0.96 a 1.11 |

![Tiempo contra tamaño](evidencias/tiempos.png)

En la serie con |C| fijo, el reparto uniforme duplica su tiempo cada vez que se duplica m (de 0.056 s con m = 8 a 0.211 s con m = 32), como predice O(|C|·m). UCB1 crece más rápido (de 0.42 s a 3.01 s) porque D también crece con m. En la serie con m fijo, los dos son lineales en |C|, porque D se mantiene casi constante (de 4.5 a 5.4). Los tiempos absolutos dependen de la máquina; las razones medido/predicho cercanas a 1 son lo que se debe reproducir.

## 4. Varianza con m pequeño

Cada consulta vale 0 o 1. La media empírica de un brazo con n consultas tiene desviación estándar √(p_c(1 − p_c)/n). Con p_c = 0.07 y n = 1, la media solo puede valer 0 o 1.

En el oráculo sintético, el 7.3 % de los brazos acierta en promedio. Con m = 1, unos 2 400 de los 32 768 brazos muestran media 1.0, empatados. El desempate por menor índice decide entonces el ganador, que sale de los primeros brazos del orden y no de los mejores. Por eso, con m ≤ 1, la precisión del ganador (6.7 % a 7.1 %) es la de una configuración cualquiera. Su media empírica es 1.0, frente a una precisión real del 7 %: es la maldición del ganador, que también se observó entre búsqueda y validación en la primera entrega.

Para distinguir el mejor brazo (p = 0.40) de los siguientes (0.37, 0.36, 0.35…), la media necesita un error menor que la diferencia: √(0.4·0.6/n) < 0.03 exige n ≈ 270 consultas solo para ese par. Con m = 10 el error es ±0.15. Además, el máximo de 32 767 medias ruidosas supera fácilmente 0.40. Por eso ningún algoritmo acierta la mejor configuración más del 8 % de las veces en la rejilla probada.

## 5. Resultados y análisis de las gráficas

Oráculo sintético, |C| = 32 768, 100 repeticiones por B, semillas 0 a 99 (iguales para los dos algoritmos):

| B | m | Uniforme | UCB1 | Acierta la mejor (unif. / UCB1) | Media empírica del ganador (unif. / UCB1) |
|---:|---:|---:|---:|---:|---:|
| 3 276 | 0.1 | 6.8 % ± 2.8 % | 6.8 % ± 2.8 % | 0 % / 0 % | 1.00 / 1.00 |
| 16 384 | 0.5 | 6.7 % ± 2.2 % | 6.7 % ± 2.2 % | 0 % / 0 % | 1.00 / 1.00 |
| 32 768 | 1 | 7.1 % ± 2.2 % | 7.1 % ± 2.2 % | 0 % / 0 % | 1.00 / 1.00 |
| 65 536 | 2 | 8.5 % ± 3.6 % | 8.2 % ± 2.9 % | 0 % / 0 % | 1.00 / 1.00 |
| 163 840 | 5 | 18.3 % ± 6.8 % | 20.7 % ± 6.9 % | 3 % / 2 % | 0.93 / 0.73 |
| 327 680 | 10 | 21.9 % ± 7.1 % | 27.1 % ± 6.8 % | 3 % / 8 % | 0.70 / 0.56 |

![Comparación con el oráculo sintético](evidencias/comparacion_sintetico.png)

- **m ≤ 1:** las dos curvas coinciden punto a punto, porque los dos algoritmos hacen las mismas consultas y eligen igual. El resultado queda en el nivel de una configuración al azar (7.3 %).
- **m = 2:** UCB1 gasta la segunda ronda en los brazos que acertaron su primera consulta. Pero todos esos brazos quedan con 2 de 2, y gana otra vez el desempate. No hay diferencia apreciable: 8.5 % contra 8.2 %, con desviaciones de 3 puntos.
- **m = 5 y m = 10:** UCB1 concentra las consultas en los brazos prometedores y gana 2.4 y 5.2 puntos. Con 100 repeticiones, el error estándar de cada media es de unos 0.7 puntos, así que la diferencia con m = 10 es clara. La media empírica de su ganador también está más cerca de la real (0.56 contra 0.70 del uniforme), porque se apoya en más consultas (en promedio unas 20 frente a 10).
- Ninguno se acerca al 40 % de la mejor configuración: con |C| = 32 768 hace falta un presupuesto mucho mayor, o reducir antes el espacio, como hace la eliminación sucesiva.

Con el oráculo de caché (150 configuraciones reales, mejor 18 %, media 8.4 %), la tendencia es la misma pero más pequeña. Con m = 10, el reparto uniforme llega a 11.2 % ± 3.5 % y UCB1 a 11.9 % ± 3.1 %. Las tablas completas están en `evidencias/comparacion_cache_resumen.csv` y la gráfica en `evidencias/comparacion_cache.png`.

## 6. Reproducción

Los comandos exactos están en [`README.md`](README.md). Todos los resultados de este resumen se regeneran con:

```bash
python entrega2/pruebas/prueba_bandidos.py
python entrega2/experimento_comparacion.py --oraculo sintetico
python entrega2/experimento_comparacion.py --oraculo cache
python entrega2/medir_tiempos.py
```
