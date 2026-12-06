"""Índice de brazo <-> configuración, en el mismo orden que ``oraculo.espacio()``.

``oraculo.espacio()`` recorre ``itertools.product`` de las ranuras en el orden
RANURAS, así que el brazo i es el número i escrito en base 8 con la ranura ``rol``
como dígito más significativo. El brazo 0 es (0, 0, 0, 0, 0) y el 32 767 es
(7, 7, 7, 7, 7). Este índice es el que usa el desempate ("menor índice").
"""

RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]
OPCIONES = 8
TEMPERATURA = 0.0


def tupla_de_indice(i, opciones=OPCIONES):
    digitos = []
    for _ in RANURAS:
        digitos.append(i % opciones)
        i //= opciones
    return tuple(reversed(digitos))


def indice_de_tupla(t, opciones=OPCIONES):
    i = 0
    for d in t:
        i = i * opciones + d
    return i


def config_de_tupla(t, temperatura=TEMPERATURA):
    c = dict(zip(RANURAS, (int(x) for x in t)))
    c["temperatura"] = temperatura
    return c
