"""Piezas comunes a los dos algoritmos: el resultado y el orden sorteado de brazos."""

import time
from dataclasses import dataclass, field


@dataclass
class ResultadoBandido:
    algoritmo: str
    presupuesto: int          # B
    K: int                    # |C|
    semilla: int
    elegido: int              # índice del brazo ganador
    media_empirica: float     # aciertos / tiradas del ganador
    tiradas_elegido: int
    consultas: int            # consultas consumidas (siempre <= B)
    brazos_tirados: int       # brazos con al menos una tirada
    segundos: float
    traza: list = field(default=None, repr=False)
    extra: dict = field(default=None)   # datos propios de cada algoritmo


def orden_sorteado(K, rng):
    """Permutación de los K brazos fijada por la semilla.

    Es lo primero que hace cada algoritmo con su generador, así que con la misma
    semilla los dos algoritmos sortean el mismo orden. Se usa para repartir el
    residuo B mod K (reparto uniforme) y para la fase inicial (UCB1).
    """
    orden = list(range(K))
    rng.shuffle(orden)
    return orden


class Cronometro:
    def __enter__(self):
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *a):
        self.segundos = time.perf_counter() - self.t0

