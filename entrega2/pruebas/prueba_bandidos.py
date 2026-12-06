"""Pruebas del reparto uniforme y de UCB1, sin GPU.

Uso, desde la raíz del repositorio:

    python entrega2/pruebas/prueba_bandidos.py
"""

import csv
import itertools
import math
import random
import sys
from collections import Counter
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))

from bandidos.comun import orden_sorteado  # noqa: E402
from bandidos.contador import Contador  # noqa: E402
from bandidos.espacio import RANURAS, indice_de_tupla, tupla_de_indice  # noqa: E402
from bandidos.oraculos import OraculoCache, OraculoSintetico  # noqa: E402
from bandidos.reparto_uniforme import reparto_uniforme  # noqa: E402
from bandidos.ucb1 import ucb1  # noqa: E402

RAIZ = AQUI.parents[1]


class OraculoAMano:
    """Brazos definidos a mano: cada uno es la lista de 0/1 de sus instancias."""

    def __init__(self, respuestas):
        self.nombre = "a_mano"
        self.K = len(respuestas)
        self.n_instancias = len(respuestas[0])
        self.ids = [str(j) for j in range(self.n_instancias)]
        self.resp = respuestas

    def recompensa(self, i, j):
        return self.resp[i][j]

    def precisiones(self):
        return [sum(r) / len(r) for r in self.resp]

    def config(self, i):
        return {"rol": i, "estrategia": 0, "formato": 0, "estilo": 0, "cierre": 0, "temperatura": 0.0}


def ucb1_ingenuo(oraculo, B, semilla):
    """UCB1 de libro, O(K) por paso, para comparar contra la versión por grupos."""
    K = oraculo.K
    rng = random.Random(semilla)
    orden = orden_sorteado(K, rng)
    c = Contador(oraculo, B, rng, guardar_traza=True)
    n, s = [0] * K, [0] * K
    for i in sorted(orden[:min(B, K)]):
        s[i] += c.tirar(i)
        n[i] += 1
    while c.consultas < B:
        t = c.consultas
        vals = [s[i] / n[i] + math.sqrt(2 * math.log(t) / n[i]) for i in range(K)]
        i = max(range(K), key=lambda k: (vals[k], -k))
        s[i] += c.tirar(i)
        n[i] += 1
    return [fila[1] for fila in c.traza]


def tiradas_por_brazo(res):
    return Counter(fila[1] for fila in res.traza)


def main():
    sint = OraculoSintetico()
    chico = OraculoSintetico(opciones=2)      # 32 brazos
    mano = OraculoAMano([[0] * 10, [1, 0] * 5, [1] * 10])
    empate = OraculoAMano([[1] * 10, [1] * 10, [1] * 10])

    r1 = reparto_uniforme(sint, 50_000, 7, guardar_traza=True)
    cuenta = tiradas_por_brazo(r1)
    base, resto = divmod(50_000, sint.K)

    r_mano_u = reparto_uniforme(mano, 30, 1, guardar_traza=True)
    r_mano_c = ucb1(mano, 30, 1)

    cache = OraculoCache()
    eval_e1 = list(csv.DictReader(open(RAIZ / "resultados" / "evaluaciones.csv", encoding="utf-8")))
    prec_cache = {tuple(cache.config(i)[r] for r in RANURAS): cache.precision(i) for i in range(cache.K)}
    coinciden = all(abs(prec_cache[tuple(int(f[r]) for r in RANURAS)] - float(f["precision"])) < 1e-9
                    for f in eval_e1)

    comprobaciones = [
        ("el índice de brazo sigue el orden de oraculo.espacio()",
         [tupla_de_indice(i) for i in range(sint.K)] == list(itertools.product(range(8), repeat=5))
         and all(indice_de_tupla(tupla_de_indice(i)) == i for i in range(sint.K))),
        ("la mejor del oráculo sintético es la de mayor precisión real",
         sint.precision(sint.mejor()) == max(sint.precisiones())),
        ("uniforme y UCB1 consumen exactamente B consultas (B < K, B = K, B no múltiplo de K)",
         all(f(sint, B, 3).consultas == B for B in (1, 3276, 32768, 50_000) for f in (reparto_uniforme, ucb1))),
        ("uniforme: cada brazo recibe B // K o B // K + 1 tiradas, y B mod K reciben una más",
         all(cuenta[i] in (base, base + 1) for i in range(sint.K))
         and sum(1 for i in range(sint.K) if cuenta[i] == base + 1) == resto),
        ("caso a mano (3 brazos, B = 30): uniforme da 10 tiradas a cada uno y elige el brazo 2",
         tiradas_por_brazo(r_mano_u) == {0: 10, 1: 10, 2: 10} and r_mano_u.elegido == 2),
        ("caso a mano (3 brazos, B = 30): UCB1 elige el brazo 2", r_mano_c.elegido == 2),
        ("empate exacto: gana el menor índice en los dos algoritmos",
         reparto_uniforme(empate, 30, 1).elegido == 0 and ucb1(empate, 30, 1).elegido == 0),
        ("la misma semilla da el mismo resultado",
         reparto_uniforme(sint, 40_000, 11).elegido == reparto_uniforme(sint, 40_000, 11).elegido
         and ucb1(sint, 40_000, 11).elegido == ucb1(sint, 40_000, 11).elegido),
        ("con B < K, UCB1 y el reparto uniforme dan el mismo resultado",
         all(reparto_uniforme(sint, 3276, s).elegido == ucb1(sint, 3276, s).elegido for s in range(10))),
        ("UCB1 por grupos tira los mismos brazos que UCB1 ingenuo O(K) por paso",
         all([f[1] for f in ucb1(chico, B, s, guardar_traza=True).traza] == ucb1_ingenuo(chico, B, s)
             for B in (20, 32, 200, 1000) for s in range(5))),
        ("oráculo de caché: 150 configuraciones con las 100 instancias de búsqueda", cache.K == 150
         and cache.n_instancias == 100),
        ("oráculo de caché: la mejor es la entregada en la E1, (1, 2, 3, 5, 1) con 18 %",
         tuple(cache.config(cache.mejor())[r] for r in RANURAS) == (1, 2, 3, 5, 1)
         and cache.precision(cache.mejor()) == 0.18),
        ("oráculo de caché: reproduce la precisión de las 140 consultas de evaluaciones.csv", coinciden),
    ]
    fallidas = 0
    for texto, ok in comprobaciones:
        print(("OK    " if ok else "FALLA ") + texto)
        fallidas += not ok
    print(f"\n{len(comprobaciones) - fallidas} de {len(comprobaciones)} comprobaciones correctas")
    raise SystemExit(1 if fallidas else 0)


if __name__ == "__main__":
    main()
