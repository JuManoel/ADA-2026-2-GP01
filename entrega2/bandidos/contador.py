"""Envoltorio que cuenta consultas y guarda la traza paso a paso.

Una consulta es un par (configuración, instancia) y vale 0 o 1. El contador vive
en nuestro código, no en el oráculo: así el número de consultas no depende de la
caché ni del tiempo.
"""


class PresupuestoAgotado(Exception):
    pass


class Contador:
    def __init__(self, oraculo, presupuesto, rng, guardar_traza=False):
        self.oraculo = oraculo
        self.presupuesto = presupuesto
        self.rng = rng
        self.consultas = 0
        self.traza = [] if guardar_traza else None

    def tirar(self, brazo, extra=None):
        """Una consulta: instancia de búsqueda al azar (con reemplazo) y su 0 o 1."""
        if self.consultas >= self.presupuesto:
            raise PresupuestoAgotado(f"se pidió la consulta {self.consultas + 1} con B = {self.presupuesto}")
        j = int(self.rng.random() * self.oraculo.n_instancias)
        r = self.oraculo.recompensa(brazo, j)
        self.consultas += 1
        if self.traza is not None:
            self.traza.append((self.consultas, brazo, self.oraculo.ids[j], r, extra))
        return r
