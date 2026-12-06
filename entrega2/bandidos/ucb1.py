"""UCB1 sobre las K configuraciones con presupuesto total B.

Algoritmo (Auer, Cesa-Bianchi y Fischer, 2002):
  1. Fase inicial: tirar una vez cada brazo.
  2. Después, en cada paso t (t = consultas hechas hasta ese momento), tirar el
     brazo con mayor índice  media_i + sqrt(2 ln t / n_i).
  3. Parar al gastar B consultas.

Manejo de B < K: la fase inicial no alcanza para todos los brazos. Se tiran los
B brazos que van primero en el orden sorteado con la semilla (el mismo orden que
usa el reparto uniforme para su residuo), en orden de índice. En ese régimen
UCB1 no llega a usar su índice y hace exactamente lo mismo que el reparto
uniforme: con la misma semilla los dos dan el mismo resultado.

Elección final: el brazo más tirado (la recomendación usual de UCB1, porque la
media de un brazo tirado una vez es muy ruidosa); empate, mayor media empírica;
empate, menor índice. Si B <= K todos los brazos tirados tienen una tirada y la
regla se reduce a la del reparto uniforme.

Desempate al elegir la tirada siguiente: mayor índice UCB; empate, menor índice
de brazo.

Implementación exacta y eficiente. Calcular el índice de los K brazos en cada
paso cuesta O(K·B). Pero dos brazos con el mismo número de tiradas n y los mismos
aciertos s tienen el mismo índice, y para un n fijo el índice crece con s. Por
eso basta mirar, para cada n distinto, el grupo con mayor s, y dentro del grupo
el brazo de menor índice (montículo). Si D es el número de valores distintos de
n en un paso, el costo es O(K log K) de la fase inicial más O(D + log K) por
paso: T = O(K log K + B·D), con D <= B/K + (número de brazos muy tirados), en la
práctica unas decenas.
"""

import heapq
import math
import random

from .comun import Cronometro, ResultadoBandido, orden_sorteado
from .contador import Contador


def ucb1(oraculo, B, semilla, guardar_traza=False):
    K = oraculo.K
    rng = random.Random(semilla)
    with Cronometro() as reloj:
        orden = orden_sorteado(K, rng)
        contador = Contador(oraculo, B, rng, guardar_traza)
        n = [0] * K
        s = [0] * K
        iniciales = sorted(orden[:min(B, K)])
        for i in iniciales:
            s[i] = contador.tirar(i)
            n[i] = 1

        # grupos[n][s] = montículo con los brazos que tienen n tiradas y s aciertos
        grupos = {}
        for i in iniciales:
            grupos.setdefault(1, {}).setdefault(s[i], []).append(i)
        for por_s in grupos.values():
            for h in por_s.values():
                heapq.heapify(h)
        max_s = {k: max(v) for k, v in grupos.items()}

        pasos, suma_d, max_d = 0, 0, 0     # D = valores distintos de n en cada paso
        while contador.consultas < B:
            d = len(max_s)
            pasos, suma_d, max_d = pasos + 1, suma_d + d, max(max_d, d)
            ln_t2 = 2.0 * math.log(contador.consultas)
            mejor_val, mejor_brazo, mejor_n = -1.0, K, 0
            for nn, ss in max_s.items():
                val = ss / nn + math.sqrt(ln_t2 / nn)
                brazo = grupos[nn][ss][0]
                if val > mejor_val or (val == mejor_val and brazo < mejor_brazo):
                    mejor_val, mejor_brazo, mejor_n = val, brazo, nn
            i, nn, ss = mejor_brazo, mejor_n, max_s[mejor_n]
            heapq.heappop(grupos[nn][ss])
            if not grupos[nn][ss]:
                del grupos[nn][ss]
                if grupos[nn]:
                    max_s[nn] = max(grupos[nn])
                else:
                    del grupos[nn]
                    del max_s[nn]
            r = contador.tirar(i, extra=round(mejor_val, 6))
            n[i] += 1
            s[i] += r
            destino = grupos.setdefault(n[i], {})
            heapq.heappush(destino.setdefault(s[i], []), i)
            if n[i] not in max_s or s[i] > max_s[n[i]]:
                max_s[n[i]] = s[i]

        elegido, clave = -1, None
        for i in range(K):
            if n[i]:
                c = (n[i], s[i] / n[i])          # más tirado; empate, mayor media
                if clave is None or c > clave:   # ">" estricto: empate total, menor índice
                    elegido, clave = i, c
    assert contador.consultas == B
    return ResultadoBandido(
        algoritmo="ucb1", presupuesto=B, K=K, semilla=semilla, elegido=elegido,
        media_empirica=s[elegido] / n[elegido], tiradas_elegido=n[elegido],
        consultas=contador.consultas, brazos_tirados=sum(1 for x in n if x),
        segundos=reloj.segundos, traza=contador.traza,
        extra={"D_medio": suma_d / pasos if pasos else 0.0, "D_max": max_d},
    )
