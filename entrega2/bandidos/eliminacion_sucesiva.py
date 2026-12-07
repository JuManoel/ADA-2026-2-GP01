"""Eliminación sucesiva (successive elimination) sobre las K configuraciones, con presupuesto B.

Algoritmo (Even-Dar, Mannor y Mansour, 2006):
  1. Conjunto activo A = todos los brazos.
  2. En cada ronda n = 1, 2, ... se tira una vez cada brazo de A. Así todos los
     brazos activos tienen las mismas n tiradas al final de la ronda.
  3. Con la media empírica de cada brazo y el radio de confianza r_n, el brazo i
     se elimina cuando su cota superior queda por debajo de la mejor cota inferior:

         media_i + r_n  <  max_j media_j − r_n        (j en A)

     Por construcción el brazo con mayor media nunca se elimina.
  4. Se para cuando queda un solo brazo o se gasta el presupuesto B.

Radio de confianza. Cada consulta vale 0 o 1, así que la desigualdad de Hoeffding
da P(|media − p| > r) <= 2·exp(−2·n·r²). Con una unión sobre los K brazos y como
mucho B rondas, y confianza 1 − δ:

         r_n = escala · sqrt( ln(2·K·B / δ) / (2·n) )         (δ = 0.05, escala = 1)

Con escala = 1 y confianza 1 − δ, el mejor brazo no se elimina nunca y todo brazo
eliminado es de verdad peor que el mejor. ``escala`` < 1 es una variante práctica
que elimina antes y pierde esa garantía; se usa solo en el experimento de
sensibilidad y está marcada como tal.

Manejo del presupuesto B (misma convención que el reparto uniforme y UCB1):
  - B < K: no alcanza para una ronda completa. Se tiran una vez los B brazos que
    van primero en el orden sorteado con la semilla (en orden de índice). No hay
    eliminación y el resultado es el mismo del reparto uniforme y de UCB1.
  - Si el presupuesto restante no alcanza para una ronda completa de los
    activos, el residuo se reparte como en el reparto uniforme: una tirada más
    a los brazos activos que van primero en el orden sorteado, sin eliminar después.
  - Si queda un solo brazo antes de gastar B, el algoritmo para y no gasta lo
    que sobra (``consultas`` < B). Es el ahorro de la eliminación.

Elección final: mayor media empírica entre los brazos activos; en empate exacto,
el de menor índice (el mismo desempate fijo de los otros dos algoritmos).

Costo: sortear el orden O(K); cada ronda recorre los |A_n| brazos activos para
tirar y para eliminar, O(|A_n|), y el número de tiradas de la ronda es |A_n|, así
que la suma de todas las rondas es O(B). En total T = O(K + B), igual que el
reparto uniforme en el peor caso (no se elimina nada) y menor cuando se elimina.
"""

import math
import random

from .comun import Cronometro, ResultadoBandido, orden_sorteado
from .contador import Contador

DELTA = 0.05
ESCALA = 1.0


def radio(n, K, B, delta=DELTA, escala=ESCALA):
    """Radio de confianza de una media de n consultas (cada una vale 0 o 1)."""
    return escala * math.sqrt(math.log(2.0 * K * B / delta) / (2.0 * n))


def eliminacion_sucesiva(oraculo, B, semilla, guardar_traza=False, delta=DELTA, escala=ESCALA):
    K = oraculo.K
    rng = random.Random(semilla)
    with Cronometro() as reloj:
        orden = orden_sorteado(K, rng)
        puesto = [0] * K
        for p, i in enumerate(orden):
            puesto[i] = p
        contador = Contador(oraculo, B, rng, guardar_traza)
        n = [0] * K
        s = [0] * K
        activos = sorted(orden[:min(B, K)]) if B < K else list(range(K))
        ronda = 0
        eliminaciones = []          # (ronda, radio, brazos eliminados)

        if B < K:
            for i in activos:       # única ronda, incompleta: no se elimina
                s[i] = contador.tirar(i, extra=1)
                n[i] = 1
            ronda = 1
        else:
            while contador.consultas < B and (len(activos) > 1 or ronda == 0):
                restante = B - contador.consultas
                if restante < len(activos):
                    # Ronda incompleta: el residuo va a los primeros del orden sorteado.
                    for i in sorted(sorted(activos, key=puesto.__getitem__)[:restante]):
                        s[i] += contador.tirar(i, extra=ronda + 1)
                        n[i] += 1
                    ronda += 1
                    break
                ronda += 1
                for i in activos:
                    s[i] += contador.tirar(i, extra=ronda)
                    n[i] += 1
                r = radio(ronda, K, B, delta, escala)
                mejor_s = max(s[i] for i in activos)
                # media_i + r >= mejor_media − r   <=>   s_i >= mejor_s − 2·r·n
                umbral = mejor_s - 2.0 * r * ronda
                quedan = [i for i in activos if s[i] >= umbral]
                if len(quedan) < len(activos):
                    caidos = [i for i in activos if s[i] < umbral]
                    eliminaciones.append((ronda, r, caidos))
                    activos = quedan

        elegido, mejor = -1, -1.0
        for i in activos:           # índice creciente + ">" estricto = gana el menor índice
            if n[i] and s[i] / n[i] > mejor:
                elegido, mejor = i, s[i] / n[i]
    assert contador.consultas <= B
    return ResultadoBandido(
        algoritmo="eliminacion", presupuesto=B, K=K, semilla=semilla, elegido=elegido,
        media_empirica=mejor, tiradas_elegido=n[elegido], consultas=contador.consultas,
        brazos_tirados=sum(1 for x in n if x), segundos=reloj.segundos, traza=contador.traza,
        extra={"rondas": ronda, "activos_final": len(activos),
               "primera_eliminacion": eliminaciones[0][0] if eliminaciones else None,
               "eliminaciones": eliminaciones, "sin_gastar": B - contador.consultas,
               "delta": delta, "escala": escala},
    )
