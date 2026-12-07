# Entrega 2 · Reparto uniforme, UCB1 y recocido simulado (G01)

Análisis y Diseño de Algoritmos · 2026-B · Universidad de Caldas · Proyecto Oráculo, ADAG1

Esta carpeta contiene dos piezas de la segunda entrega: los bandidos y la metaheurística. El **reparto uniforme** del presupuesto es la línea base y **UCB1** es la variante. Los dos se comparan con los mismos presupuestos B y 100 repeticiones, sobre las **respuestas reales del modelo** `Qwen/Qwen3-1.7B` guardadas en la caché. La metaheurística es un recocido simulado sobre la búsqueda local de la primera entrega. El código de la primera entrega no se modifica.

Para ejecutar los scripts no hace falta GPU: basta Python 3.10 o superior, con solo la biblioteca estándar. Las gráficas necesitan `matplotlib` (`pip install matplotlib`); sin él, los scripts guardan las tablas y omiten la gráfica. Para ampliar la caché con más configuraciones sí hace falta GPU: ver `colab_ampliar_cache.ipynb`.

## Origen de los datos

Todas las cifras, tablas, gráficas, controles y pruebas de esta carpeta salen de respuestas reales de `Qwen/Qwen3-1.7B`. La única excepción es el contraejemplo construido (A1, B1) de la metaheurística: lo construimos nosotros con valores escritos a mano, como indicó el monitor, y está marcado como tal. Esas respuestas se generaron con GPU T4 en Colab durante la primera entrega, con temperatura 0.0 y semilla 1, y están en `resultados/cache_oraculo.json.gz`.

- Hay exactamente **150 configuraciones** con respuesta para las 100 instancias de búsqueda del curso: 149 de la búsqueda de la E1 y la configuración entregada, que además tiene las 87 de validación. Esas 87 no se usan.
- El oráculo de caché (`bandidos/oraculos.py`) no genera nada: para cada consulta lee el 0 o 1 que el modelo obtuvo en ese par (configuración, instancia).
- Lo único nuevo en esta entrega es qué instancias sortea cada algoritmo. Se sortean con la semilla indicada en cada comando.
- Las pruebas usan la caché real, un recorte de ella (sus 32 primeras configuraciones) y tres casos de 3 brazos escritos a mano con valores explícitos.
- Con los datos propios (`datos de  prueba/datos_visibles_100.json`) todavía no hay respuestas del modelo. Se generan con el cuaderno de Colab.

Las evidencias de `evidencias/` se generaron el 7 de diciembre de 2026 en un equipo Linux (Intel Xeon, 4 núcleos, Python 3.13). Los tiempos cambian de una máquina a otra; los demás resultados son idénticos en cualquier equipo con la misma semilla.

## Definiciones

| Elemento | Definición |
|---|---|
| Brazos | Las configuraciones con respuesta completa en la caché real: \|C\| = K = 150, numeradas en el orden de `oraculo.espacio()`. El espacio completo tiene 32 768 (5 ranuras × 8 opciones, temperatura 0.0). Generar todas sería inviable: unos 76 días de T4. |
| Consulta | Un par (configuración, instancia). Devuelve 1 si la respuesta del modelo cumple todas las restricciones de la instancia y 0 si no. La instancia se sortea con reemplazo entre las **100 de búsqueda**. |
| Presupuesto B | Número total de consultas. Un contador propio verifica que cada ejecución consume exactamente B. |
| Reparto uniforme | Cada brazo recibe B // K consultas; los B mod K primeros brazos de un orden sorteado con la semilla reciben una más. Gana la mayor media empírica; en empate exacto, el menor índice. |
| UCB1 | Una tirada por brazo y después el brazo con mayor media + √(2 ln t / n). Gana el brazo más tirado; en empate, el de mayor media, y si sigue el empate, el de menor índice. |
| B < K | Ninguno alcanza a tirar todos los brazos. Los dos tiran una vez los B primeros brazos del mismo orden sorteado y eligen igual, así que con la misma semilla dan el mismo resultado. |
| Precisión en búsqueda | Fracción de las 100 instancias que la configuración ganadora acierta según las respuestas del modelo. Solo se reporta y no cuenta en B. |

Los desempates se fijaron antes de correr los experimentos y no se han cambiado.

## Comandos de control

Todos se ejecutan desde la raíz del repositorio.

```bash
# 1. Pruebas de corrección (13 comprobaciones, unos 2 s)
python entrega2/pruebas/prueba_bandidos.py

# 2. Una ejecución de cada algoritmo, con traza paso a paso
python entrega2/control.py --algoritmo uniforme --B 1500 --semilla 1
python entrega2/control.py --algoritmo ucb1     --B 1500 --semilla 1

# 3. Un caso con 100 repeticiones (semillas 0 a 99), sin traza
python entrega2/control.py --algoritmo ucb1 --B 1500 --semilla 0 --repeticiones 100 --sin-traza

# 4. Comparación con 100 repeticiones por B (B = 15, 75, 150, 300, 750 y 1 500; unos 2 s)
python entrega2/experimento_comparacion.py

# 5. Tiempo del algoritmo contra el tamaño, 6 tamaños por serie (unos 10 s)
python entrega2/medir_tiempos.py
```

`control.py` imprime la configuración ganadora, su precisión en búsqueda, las consultas consumidas y el tiempo. Además guarda dos archivos en `entrega2/evidencias/`:

- `control_<algoritmo>_cache_curso_B<B>_s<semilla>_r<repeticiones>.json`, con el resultado;
- `traza_<algoritmo>_cache_curso_B<B>_s<semilla>.csv`, con una fila por consulta: paso, brazo, configuración, instancia, recompensa e índice UCB.

Salida esperada del primer caso de control (el tiempo depende de la máquina):

```
oráculo de caché real: resultados/cache_oraculo.json.gz · 100 instancias de búsqueda (curso)
uniforme · oráculo cache_curso · K = 150 brazos · B = 1500 (m = 10 por brazo) · semilla 1 · 1 repetición(es)
mejor configuración real: (1, 2, 3, 5, 1) con 18%

repetición 0 (semilla 1):
  configuración ganadora  (1, 1, 0, 0, 0), temperatura 0.0
  precisión en búsqueda   9% (real, sobre las 100 instancias)
  media empírica          0.400 en 10 tirada(s)
  consultas consumidas    1500 de B = 1500
```

## Resultados (K = 150 configuraciones reales)

Se hicieron 100 repeticiones por B, con semillas 0 a 99. La tabla da la precisión en búsqueda del ganador, como media ± desviación estándar. La mejor de las 150 configuraciones acierta 18 % (es la entregada en la E1) y el promedio de las 150 es 8.4 %.

| B | m | Reparto uniforme | UCB1 |
|---:|---:|---:|---:|
| 15 | 0.1 | 8.5 % ± 3.1 % | 8.5 % ± 3.1 % |
| 75 | 0.5 | 8.6 % ± 2.9 % | 8.6 % ± 2.9 % |
| 150 | 1 | 7.7 % ± 2.0 % | 7.7 % ± 2.0 % |
| 300 | 2 | 9.8 % ± 3.4 % | 10.2 % ± 3.4 % |
| 750 | 5 | 9.8 % ± 3.1 % | 10.9 % ± 3.1 % |
| 1 500 | 10 | 11.2 % ± 3.5 % | 11.9 % ± 3.1 % |

![Comparación](evidencias/comparacion_cache_curso.png)

![Tiempo del algoritmo contra el tamaño](evidencias/tiempos_cache_curso.png)

El análisis completo, con la deducción de T(n) y la explicación de la varianza, está en [`RESUMEN_TECNICO.md`](RESUMEN_TECNICO.md).

## Metaheurística: recocido simulado sobre la búsqueda local

`metaheuristica/` contiene un recocido simulado que se compara con la búsqueda local por coordenadas de la E1. La búsqueda local de la E1 no se copia ni se modifica: `metaheuristica/cargar_e1.py` ejecuta sus celdas de `notebooks/01_busqueda.ipynb` con `exec` y le pasa un oráculo que lee las respuestas reales de la caché. Re-ejecutada así, la E1 reproduce exactamente su resultado: 140 configuraciones, 20 podas y (1, 2, 3, 5, 1) con 18 %.

**Espacio y vecinos.** Un vecino cambia una sola ranura a otra opción. Solo se usan vecinos que tienen respuestas reales en la caché; los que no las tienen no se evalúan ni se les inventa un valor. Si se pide uno así, el oráculo lanza `SinRespuestaReal`. Las 150 configuraciones forman dos grupos conectados por vecinos: uno de 99, que contiene la mejor (18 %), y otro de 51, cuya mejor configuración acierta 12 %.

**Recocido.** En cada paso se elige al azar un vecino real. Si es mejor o igual, se acepta; si es peor, se acepta con probabilidad e^(Δ/T). La temperatura se enfría de forma geométrica, T_k = 0.02 · 0.95^k, durante 200 pasos. Una evaluación es la precisión sobre las 100 instancias de búsqueda, es decir, 100 consultas. Cada configuración se cuenta una sola vez.

**Contraejemplo construido (A1, B1).** Este caso lo construimos nosotros, como indicó el monitor, y **no es un resultado del modelo**. Tiene 2 ranuras (A = `rol`, B = `estrategia`) y 2 opciones por ranura. Los valores son aciertos sobre 2 instancias y están escritos a mano en `metaheuristica/tabla_construida.py`:

| | B1 | B2 |
|---|---:|---:|
| **A1** | 1 | 0 |
| **A2** | 0 | 2 |

- **Búsqueda local de la E1** (sin modificar): parte de (A1, B1) con 1. Prueba (A2, B1) = 0 y (A1, B2) = 0, no mejora y **se queda en 1**.
- **Recocido** (semilla 1, T0 = 0.5, α = 0.95):
  - paso 1: rechaza (A2, B1) = 0, que tenía probabilidad 0.37 de aceptarse;
  - paso 2: **acepta el paso malo** a (A1, B2) = 0, con probabilidad 0.35;
  - paso 3: pasa a (A2, B2) = **2**.

Con semillas de 0 a 99, el recocido llega a 2 en 82 de 100. La temperatura inicial depende de la escala del objetivo. Aquí un paso malo cuesta 0.5 de precisión, así que T0 = 0.5 lo acepta al inicio con probabilidad e⁻¹. Con la T0 = 0.02 del caso real, el recocido no sale en ninguna de las 100 semillas.

**Caso real complementario (datos del modelo).** El mismo patrón aparece en las respuestas reales. Se toma A = formato y B = estilo, con las demás ranuras fijas en rol 1, estrategia 2 y cierre 1. Las cuatro configuraciones son reales:

| | estilo 3 (B1) | estilo 5 (B2) |
|---|---:|---:|
| **formato 0 (A1)** | 15 % | 11 % |
| **formato 3 (A2)** | 15 % | **18 %** |

La búsqueda local de la E1, sin modificar, parte de (A1, B1) con 15 %. Cambiar solo el formato empata (15 %), y la E1 conserva la opción vigente; cambiar solo el estilo empeora (11 %). Por eso se queda en (A1, B1) con 15 %. El recocido, desde el mismo punto y con la semilla 1, acepta el empate y en el paso 2 llega a (A2, B2) con 18 %.

Hay un segundo caso, con la vecindad completa. (1, 4, 0, 5, 0), donde termina el reinicio 1 de la E1 con 16 %, tiene respuesta real para sus 35 vecinos y ninguno es mejor (el mejor vecino acierta 14 %). El recocido sale de ahí y llega al 18 % en 4 de 100 semillas (44, 52, 90 y 98).

**Comparación** desde las 150 configuraciones reales: una búsqueda local por inicio y 10 recocidos por inicio (semillas 0 a 9).

| Método | Precisión final | Llega al 18 % | Configuraciones evaluadas (consultas) |
|---|---:|---:|---:|
| Búsqueda local | 14.7 % ± 2.8 % | 23 % | 30.8 (3 084) |
| Recocido simulado | 15.2 % ± 2.4 % | 29 % | 32.2 (3 221) |

Frente a la búsqueda local desde el mismo inicio, el recocido queda mejor en 185 corridas, igual en 1 291 y peor en 24, de 1 500.

![Recocido contra búsqueda local](evidencias/metaheuristica/experimento_recocido.png)

```bash
python entrega2/pruebas/prueba_metaheuristica.py                                   # 14 comprobaciones
python entrega2/metaheuristica/contraejemplo_construido.py --semilla 1             # contraejemplo construido (A1, B1)
python entrega2/metaheuristica/contraejemplo.py                                    # caso real: patrón (A1, B1) y (1, 4, 0, 5, 0)
python entrega2/metaheuristica/control_recocido.py --inicial 1,4,0,5,0 --semilla 44 # una corrida con traza
python entrega2/metaheuristica/experimento_recocido.py                             # comparación completa (unos 5 s)
```

Las trazas y resultados quedan en `evidencias/metaheuristica/`. En las del recocido hay una fila por paso, con la temperatura, el vecino, Δ, la probabilidad de aceptar y la decisión.

## Ampliar la caché con el modelo real

`colab_ampliar_cache.ipynb` genera en Colab, con GPU T4, las respuestas reales de más configuraciones. Cada par (configuración, instancia) se genera una sola vez, y el avance se guarda en Drive para poder reanudar. Sus parámetros son `DATOS` (`"curso"` o `"propios"`) y `K_FINAL` (número total de configuraciones). Los dos archivos que descarga se ponen en `entrega2/cache/`, y desde ese momento los scripts los usan solos. Para los datos propios se agrega `--datos propios`.

Costo estimado, a partir de los 200 s por configuración de 100 instancias medidos en la primera entrega:

| K final | Datos del curso (100 instancias; ya hay 150) | Datos propios (40 instancias; se parte de 0) |
|---:|---:|---:|
| 256 | ≈ 5.9 h de T4 | ≈ 5.7 h de T4 |
| 500 | ≈ 19.4 h | ≈ 11.1 h |
| 1 000 | ≈ 47.2 h | ≈ 22.2 h |

Los datos propios tienen 40 instancias de búsqueda y 25 de validación, no 100 y 87. Usarlos es una desviación del enunciado que hay que confirmar con la profesora.

## Contenido

| Ruta | Qué es |
|---|---|
| `bandidos/espacio.py` | Índice de brazo ↔ configuración, en el orden de `oraculo.espacio()`. |
| `bandidos/oraculos.py` | Oráculo de caché: repite las respuestas reales del modelo. |
| `bandidos/contador.py` | Contador de consultas y traza; impide pasar de B. |
| `bandidos/reparto_uniforme.py` | Reparto uniforme. |
| `bandidos/ucb1.py` | UCB1, implementación exacta por grupos. |
| `control.py` | Script de control por línea de comandos. |
| `experimento_comparacion.py` | Uniforme contra UCB1, 100 repeticiones por B. |
| `medir_tiempos.py` | Tiempo del algoritmo contra el modelo de costo, 6 tamaños por serie. |
| `colab_ampliar_cache.ipynb` | Cuaderno de Colab (GPU T4) para generar más configuraciones reales. |
| `pruebas/prueba_bandidos.py` | Pruebas de corrección de los bandidos. |
| `metaheuristica/` | Recocido simulado, búsqueda local restringida, carga de la búsqueda de la E1, contraejemplo construido (`tabla_construida.py`, `contraejemplo_construido.py`) y caso real (`contraejemplo.py`). |
| `pruebas/prueba_metaheuristica.py` | Pruebas del recocido y del contraejemplo. |
| `evidencias/` | Control, trazas, comparación y tiempos de los bandidos. |
| `evidencias/metaheuristica/` | Contraejemplo, trazas, comparación y reproducción de la E1. |
| `RESUMEN_TECNICO.md` | Resumen técnico para anexar al informe. |
