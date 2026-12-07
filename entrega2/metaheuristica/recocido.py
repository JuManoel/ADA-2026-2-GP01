"""Recocido simulado y búsqueda local por coordenadas sobre las configuraciones reales.

Espacio: las configuraciones con respuestas reales en la caché (150). Vecino:
cambiar una sola ranura a otra opción, si la configuración resultante tiene
respuestas reales. Una evaluación es la precisión sobre las 100 instancias de
búsqueda (100 consultas), como en la primera entrega; una configuración ya
evaluada no se vuelve a contar.

Recocido simulado (Kirkpatrick et al., 1983):
  - en cada paso se sortea un vecino real uniforme;
  - Δ = p(vecino) − p(actual); se acepta si Δ >= 0, o con probabilidad e^(Δ/T);
  - enfriamiento geométrico T_k = T0 · α^k;
  - se detiene tras ``pasos`` pasos o si la configuración actual no tiene vecinos reales;
  - devuelve la mejor configuración vista (empate: la primera encontrada).

Búsqueda local restringida: la regla de ascenso_por_coordenadas de la E1 (ranuras
en orden, mejor opción de la ranura, en empate se conserva la vigente y si no la
de menor índice, hasta 3 pasadas o una pasada sin mejora), pero mirando solo las
opciones con respuestas reales en el punto actual. No usa poda.
"""

import math
import random
import time

from .espacio_real import RANURAS, a_config

T0 = 0.02        # con T0, perder 2 puntos de precisión se acepta con probabilidad e^-1
ALFA = 0.95      # enfriamiento geométrico
PASOS = 200
MAX_PASADAS = 3  # el mismo tope de la primera entrega


class Evaluador:
    """Memo de evaluaciones: cada configuración se consulta al oráculo una sola vez."""

    def __init__(self, oraculo):
        self.oraculo = oraculo
        self.memo = {}

    def __call__(self, t):
        if t not in self.memo:
            self.memo[t] = self.oraculo.evaluar(a_config(t)).precision
        return self.memo[t]


def recocido(oraculo, inicial, semilla, t0=T0, alfa=ALFA, pasos=PASOS, opciones=None):
    rng = random.Random(semilla)
    ev = Evaluador(oraculo)
    consultas0 = oraculo.consultas
    reloj = time.perf_counter()
    actual = tuple(inicial)
    p_actual = ev(actual)
    mejor, p_mejor = actual, p_actual
    traza = [{"paso": 0, "T": t0, "actual": actual, "p_actual": p_actual, "vecino": None,
              "p_vecino": None, "delta": None, "prob": None, "acepta": None,
              "mejor": mejor, "p_mejor": p_mejor}]
    T = t0
    for k in range(1, pasos + 1):
        vecinos = oraculo.vecinos(actual, opciones)
        if not vecinos:
            break
        v = vecinos[int(rng.random() * len(vecinos))]
        p_v = ev(v)
        delta = p_v - p_actual
        prob = 1.0 if delta >= 0 else math.exp(delta / T)
        acepta = delta >= 0 or rng.random() < prob
        if acepta:
            actual, p_actual = v, p_v
            if p_actual > p_mejor:
                mejor, p_mejor = actual, p_actual
        traza.append({"paso": k, "T": T, "actual": actual, "p_actual": p_actual, "vecino": v,
                      "p_vecino": p_v, "delta": round(delta, 4), "prob": round(prob, 4),
                      "acepta": acepta, "mejor": mejor, "p_mejor": p_mejor})
        T *= alfa
    return {"algoritmo": "recocido", "inicial": tuple(inicial), "semilla": semilla,
            "mejor": mejor, "p_mejor": p_mejor, "final": actual, "p_final": p_actual,
            "evaluadas": len(ev.memo), "consultas": oraculo.consultas - consultas0,
            "pasos": len(traza) - 1, "segundos": time.perf_counter() - reloj, "traza": traza}


def local_restringida(oraculo, inicial, opciones=None, max_pasadas=MAX_PASADAS):
    ev = Evaluador(oraculo)
    consultas0 = oraculo.consultas
    reloj = time.perf_counter()
    actual = list(inicial)
    p_actual = ev(tuple(actual))
    traza = [{"pasada": 0, "ranura": "inicial", "actual": tuple(actual), "p_actual": p_actual}]
    for pasada in range(1, max_pasadas + 1):
        mejoro = False
        for k, r in enumerate(RANURAS):
            permitidas = range(8) if opciones is None else opciones[r]
            candidatas = {}
            for o in permitidas:
                t = tuple(actual[:k] + [o] + actual[k + 1:])
                if o == actual[k] or t in oraculo.reales:
                    candidatas[o] = ev(t)
            mejor_p = max(candidatas.values())
            mejor_o = actual[k] if candidatas[actual[k]] == mejor_p \
                else min(o for o, p in candidatas.items() if p == mejor_p)
            if mejor_p > p_actual:
                mejoro = True
            actual[k], p_actual = mejor_o, max(p_actual, mejor_p)
            traza.append({"pasada": pasada, "ranura": r, "opciones_reales": sorted(candidatas),
                          "precisiones": {o: candidatas[o] for o in sorted(candidatas)},
                          "actual": tuple(actual), "p_actual": p_actual})
        if not mejoro:
            break
    return {"algoritmo": "local", "inicial": tuple(inicial), "mejor": tuple(actual), "p_mejor": p_actual,
            "evaluadas": len(ev.memo), "consultas": oraculo.consultas - consultas0,
            "segundos": time.perf_counter() - reloj, "traza": traza}
