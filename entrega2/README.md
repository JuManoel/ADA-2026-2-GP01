# Entrega 2 · Reparto uniforme y UCB1 (G01)

Análisis y Diseño de Algoritmos · 2026-B · Universidad de Caldas · Proyecto Oráculo, ADAG1

Esta carpeta contiene la pieza de bandidos de la segunda entrega: el **reparto uniforme** del presupuesto como línea base y **UCB1** como variante, comparados con los mismos presupuestos B y 100 repeticiones. El código de la primera entrega no se modifica; la solución base sigue funcionando igual (`python pruebas/prueba_busqueda_simulada.py` sigue dando 9 de 9).

Todo corre sin GPU, con Python 3.10 o superior y solo la biblioteca estándar. Las gráficas necesitan `matplotlib` (`pip install matplotlib`); sin él, los scripts guardan las tablas y omiten la gráfica.

## Definiciones

| Elemento | Definición |
|---|---|
| Brazos | Las \|C\| = 32 768 configuraciones (5 ranuras × 8 opciones, temperatura 0.0), numeradas en el orden de `oraculo.espacio()`: el brazo 0 es (0, 0, 0, 0, 0) y el 32 767 es (7, 7, 7, 7, 7). |
| Consulta | Un par (configuración, instancia). Devuelve 1 si la respuesta cumple todas las restricciones de la instancia y 0 si no. La instancia se sortea con reemplazo entre las **100 de búsqueda**; las 87 de validación no se usan. |
| Presupuesto B | Número total de consultas. Un contador propio verifica que cada ejecución consume exactamente B. |
| Reparto uniforme | Cada brazo recibe B // \|C\| consultas; los B mod \|C\| primeros brazos de un orden sorteado con la semilla reciben una más. Gana la mayor media empírica; en empate exacto, el menor índice. |
| UCB1 | Una tirada por brazo y después el brazo con mayor media + √(2 ln t / n). Gana el brazo más tirado; empate, mayor media; empate, menor índice. |
| B < \|C\| | Ninguno de los dos alcanza a tirar todos los brazos. Los dos tiran una vez los B primeros brazos del mismo orden sorteado y eligen igual, así que con la misma semilla dan el mismo resultado. |
| Precisión en búsqueda | Fracción real de las 100 instancias que acierta la configuración ganadora. Se calcula con el oráculo al final, solo para reportar, y no cuenta en B. |

Los desempates se fijaron antes de correr los experimentos y no se han cambiado.

## Oráculos sin GPU

| Oráculo | Brazos | Qué es |
|---|---|---|
| `sintetico` | 32 768 | Mundo reproducible (semilla 2026): en cada ranura hay una opción limpia, dos pesadas y cinco medias que rompen instancias sorteadas con crc32. La mejor configuración acierta 40 % y la media del espacio es 7.3 %. |
| `cache` | 150 | Repite las respuestas reales del modelo `Qwen/Qwen3-1.7B` guardadas en `resultados/cache_oraculo.json.gz` (primera entrega). Solo esas 150 configuraciones tienen las 100 instancias de búsqueda. La mejor es la entregada en la E1, (1, 2, 3, 5, 1), con 18 %. |

## Comandos de control

Todos se ejecutan desde la raíz del repositorio.

```bash
# 1. Pruebas de corrección (13 comprobaciones, menos de 2 s)
python entrega2/pruebas/prueba_bandidos.py

# 2. Una ejecución de cada algoritmo, con traza paso a paso
python entrega2/control.py --algoritmo uniforme --B 32768 --semilla 1 --oraculo sintetico
python entrega2/control.py --algoritmo ucb1     --B 32768 --semilla 1 --oraculo sintetico
python entrega2/control.py --algoritmo uniforme --B 1500  --semilla 1 --oraculo cache
python entrega2/control.py --algoritmo ucb1     --B 1500  --semilla 1 --oraculo cache

# 3. Varias repeticiones de un caso (semillas 0 a 99), sin traza
python entrega2/control.py --algoritmo ucb1 --B 327680 --semilla 0 --repeticiones 100 --sin-traza

# 4. Comparación con 100 repeticiones por B (unos 2 min con el sintético, 1 s con la caché)
python entrega2/experimento_comparacion.py --oraculo sintetico
python entrega2/experimento_comparacion.py --oraculo cache

# 5. Tiempo contra tamaño, 6 tamaños por serie (unos 20 s)
python entrega2/medir_tiempos.py

# 6. La solución de la primera entrega sigue funcionando
python pruebas/prueba_busqueda_simulada.py
```

`control.py` imprime la configuración ganadora, su precisión en búsqueda, las consultas consumidas y el tiempo. Además guarda en `entrega2/evidencias/` el archivo `control_<algoritmo>_<oraculo>_B<B>_s<semilla>_r<repeticiones>.json` y la traza `traza_<algoritmo>_<oraculo>_B<B>_s<semilla>.csv`, con una fila por consulta: paso, brazo, configuración, instancia, recompensa e índice UCB.

Salida esperada del primer caso de control:

```
uniforme · oráculo sintetico · K = 32768 brazos · B = 32768 (m = 1 por brazo) · semilla 1 · 1 repetición(es)
mejor configuración real: (6, 5, 4, 0, 4) con 40%

repetición 0 (semilla 1):
  configuración ganadora  (0, 0, 1, 3, 2), temperatura 0.0
  precisión en búsqueda   2% (real, sobre las 100 instancias)
  media empírica          1.000 en 1 tirada(s)
  consultas consumidas    32768 de B = 32768
```

El tiempo depende de la máquina; los demás valores son iguales en cualquier equipo con la misma semilla.

## Resultados

Oráculo sintético, \|C\| = 32 768, 100 repeticiones por B (semillas 0 a 99). Precisión en búsqueda del ganador, media ± desviación estándar:

| B | m | Reparto uniforme | UCB1 |
|---:|---:|---:|---:|
| 3 276 | 0.1 | 6.8 % ± 2.8 % | 6.8 % ± 2.8 % |
| 16 384 | 0.5 | 6.7 % ± 2.2 % | 6.7 % ± 2.2 % |
| 32 768 | 1 | 7.1 % ± 2.2 % | 7.1 % ± 2.2 % |
| 65 536 | 2 | 8.5 % ± 3.6 % | 8.2 % ± 2.9 % |
| 163 840 | 5 | 18.3 % ± 6.8 % | 20.7 % ± 6.9 % |
| 327 680 | 10 | 21.9 % ± 7.1 % | 27.1 % ± 6.8 % |

![Comparación con el oráculo sintético](evidencias/comparacion_sintetico.png)

![Tiempo contra tamaño](evidencias/tiempos.png)

El análisis completo, con la deducción de T(n) y la explicación de la varianza, está en [`RESUMEN_TECNICO.md`](RESUMEN_TECNICO.md).

## Contenido

| Ruta | Qué es |
|---|---|
| `bandidos/espacio.py` | Índice de brazo ↔ configuración, en el orden de `oraculo.espacio()`. |
| `bandidos/oraculos.py` | Oráculo sintético y oráculo de caché. |
| `bandidos/contador.py` | Contador de consultas y traza; impide pasar de B. |
| `bandidos/reparto_uniforme.py` | Reparto uniforme. |
| `bandidos/ucb1.py` | UCB1, implementación exacta por grupos. |
| `control.py` | Script de control por línea de comandos. |
| `experimento_comparacion.py` | Uniforme contra UCB1, 100 repeticiones por B. |
| `medir_tiempos.py` | Tiempo medido contra el modelo de costo, 6 tamaños por serie. |
| `pruebas/prueba_bandidos.py` | Pruebas de corrección. |
| `evidencias/` | Resultados, trazas, tablas y gráficas generados por los comandos anteriores. |
| `RESUMEN_TECNICO.md` | Resumen técnico para anexar al informe. |
