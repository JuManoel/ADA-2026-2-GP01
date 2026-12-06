"""Reparto uniforme del presupuesto B entre las K configuraciones.

Definición (enunciado): asignar m consultas a cada una de las |C| configuraciones,
con B = |C|·m, y quedarse con la de mayor media empírica.

Regla para B que no es múltiplo de K:
  - cada brazo recibe B // K tiradas;
  - los B mod K brazos que van primero en un orden sorteado con la semilla
    reciben una tirada más.
Si B < K, solo B brazos reciben una tirada y los demás no participan en la
elección (no tienen media).

Elección: mayor media empírica entre los brazos con al menos una tirada; en caso
de empate exacto, el de menor índice. Este desempate es fijo.

Costo: O(K) para sortear el orden y elegir, más O(1) por tirada, es decir
T(|C|, m) = O(|C| + B) = O(|C|·m) cuando m >= 1.
"""

import random

from .comun import Cronometro, ResultadoBandido, orden_sorteado
from .contador import Contador


def reparto_uniforme(oraculo, B, semilla, guardar_traza=False):
    K = oraculo.K
    rng = random.Random(semilla)
    with Cronometro() as reloj:
        orden = orden_sorteado(K, rng)
        contador = Contador(oraculo, B, rng, guardar_traza)
        base, resto = divmod(B, K)
        n = [base] * K
        for i in orden[:resto]:
            n[i] += 1
        aciertos = [0] * K
        # Los brazos se recorren en orden de índice; el orden no cambia el resultado.
        for i in range(K):
            s = 0
            for _ in range(n[i]):
                s += contador.tirar(i)
            aciertos[i] = s
        elegido, mejor = -1, -1.0
        for i in range(K):          # índice creciente + ">" estricto = gana el menor índice
            if n[i] and aciertos[i] / n[i] > mejor:
                elegido, mejor = i, aciertos[i] / n[i]
    assert contador.consultas == B
    return ResultadoBandido(
        algoritmo="uniforme", presupuesto=B, K=K, semilla=semilla, elegido=elegido,
        media_empirica=mejor, tiradas_elegido=n[elegido], consultas=contador.consultas,
        brazos_tirados=sum(1 for x in n if x), segundos=reloj.segundos, traza=contador.traza,
    )
