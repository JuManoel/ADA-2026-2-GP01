"""Contraejemplo CONSTRUIDO por el equipo (no son resultados del modelo).

El monitor indicó que el caso "(A1, B1) y se queda en 1" lo construyen los
estudiantes. Es un ejemplo pequeño con 2 ranuras y 2 opciones, con valores
escritos a mano:

                 B1   B2
           A1     1    0
           A2     0    2

Cada valor es el número de aciertos sobre 2 instancias, así que la precisión es
valor / 2. Desde (A1, B1) cada cambio de una sola ranura da 0, y el óptimo 2
solo se alcanza cambiando las dos ranuras.

La ranura A es ``rol`` y la ranura B es ``estrategia``; la opción 1 es el índice
0 y la opción 2 es el índice 1. Las otras tres ranuras quedan fijas en 0. Así el
caso se puede pasar sin cambios a la búsqueda local de la E1 y al recocido.
"""

from .espacio_real import RANURAS, Resultado, SinRespuestaReal, a_tupla

# (índice de A, índice de B) -> aciertos sobre N_INSTANCIAS
VALORES = {(0, 0): 1,   # (A1, B1)
           (1, 0): 0,   # (A2, B1)
           (0, 1): 0,   # (A1, B2)
           (1, 1): 2}   # (A2, B2)
N_INSTANCIAS = 2
NOMBRES = {0: "1", 1: "2"}
OPCIONES = {"rol": [0, 1], "estrategia": [0, 1], "formato": [0], "estilo": [0], "cierre": [0]}
A1B1 = (0, 0, 0, 0, 0)


def nombre(t):
    return f"(A{NOMBRES[t[0]]}, B{NOMBRES[t[1]]})"


class OraculoTabla:
    """Misma interfaz que OraculoReal, pero responde con la tabla construida."""

    def __init__(self, valores=VALORES, n=N_INSTANCIAS):
        self.valores = dict(valores)
        self.n = n
        self.busqueda = [{"id": f"c{j}"} for j in range(n)]
        self.reales = {(a, b, 0, 0, 0) for a, b in self.valores}
        self.consultas = 0
        self.llamadas = 0

    def _aciertos(self, t):
        if t not in self.reales:
            raise SinRespuestaReal(f"{t} no está en la tabla construida")
        return self.valores[(t[0], t[1])]

    def evaluar(self, config, instancias=None, semilla=1, **_):
        t = a_tupla(config)
        k = self._aciertos(t)
        self.llamadas += 1
        self.consultas += self.n
        # Las primeras k instancias se aciertan y el resto falla.
        trazas = [{"id": x["id"], "violo": "tabla_construida", "salida": ""} for x in self.busqueda[k:]]
        return Resultado(k / self.n, trazas, self.n)

    def precision(self, t):
        return self._aciertos(t) / self.n

    def vecinos(self, t, opciones=None):
        salida = []
        for k, r in enumerate(RANURAS):
            for o in (OPCIONES if opciones is None else opciones)[r]:
                if o != t[k]:
                    v = t[:k] + (o,) + t[k + 1:]
                    if v in self.reales:
                        salida.append(v)
        return salida
