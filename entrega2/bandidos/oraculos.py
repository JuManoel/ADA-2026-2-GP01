"""Oráculos sin GPU para los bandidos.

``OraculoCache`` repite respuestas reales del modelo ``Qwen/Qwen3-1.7B`` ya
generadas y guardadas en caché. No genera nada ni necesita GPU. Expone:

    o.K                 número de brazos (configuraciones)
    o.n_instancias      número de instancias de búsqueda (100)
    o.ids               id de cada instancia, en orden
    o.recompensa(i, j)  0 o 1: si la configuración i cumple todas las
                        restricciones de la instancia j
    o.precision(i)      fracción de las instancias de búsqueda que la
                        configuración i acierta (la "media real" del brazo)
    o.config(i)         diccionario {rol, ..., cierre, temperatura}

Con temperatura 0.0 el oráculo real es determinista: la misma configuración y la
misma instancia dan siempre el mismo 0 o 1. Por eso la aleatoriedad de una
tirada está en qué instancia se sortea, no en la respuesta.

Cada configuración se guarda como una máscara de bits de 100 posiciones: el bit j
vale 1 si la configuración acierta la instancia j. Así una tirada cuesta O(1).
"""

import gzip
import hashlib
import json
from pathlib import Path

from .espacio import RANURAS, config_de_tupla, indice_de_tupla, tupla_de_indice

RAIZ = Path(__file__).resolve().parents[2]
CACHE = RAIZ / "resultados" / "cache_oraculo.json.gz"
DATOS = RAIZ / "datos_visibles.json"
DATOS_PROPIOS = RAIZ / "datos de  prueba" / "datos_visibles_100.json"
# Cachés que genera entrega2/colab_ampliar_cache.ipynb (si ya se descargaron).
CACHE_AMPLIADA = {"curso": RAIZ / "entrega2" / "cache" / "cache_curso.json.gz",
                  "propios": RAIZ / "entrega2" / "cache" / "cache_propios.json.gz"}
MODELO = "Qwen/Qwen3-1.7B"
SEMILLA_CACHE = "1"


def ids_busqueda(ruta=DATOS):
    """Los ids de las 100 instancias de búsqueda (nunca las 87 de validación)."""
    datos = json.load(open(ruta, encoding="utf-8"))
    return [str(x["id"]) for x in datos if x["split"] == "busqueda"]


def _popcount(x):
    return bin(x).count("1")


class OraculoCache:
    """Repite respuestas reales del modelo guardadas en caché. No genera nada.

    Con ``datos="curso"`` (por defecto) lee la caché de la primera entrega,
    ``resultados/cache_oraculo.json.gz``, más ``entrega2/cache/cache_curso.json.gz``
    si existe. Los brazos son las configuraciones que tienen respuesta para las
    100 instancias de búsqueda del curso: 150 con la caché de la E1.

    Con ``datos="propios"`` usa las 40 instancias de búsqueda de
    ``datos de  prueba/datos_visibles_100.json`` y la caché
    ``entrega2/cache/cache_propios.json.gz``, que genera el cuaderno de Colab.

    Los brazos se ordenan por su índice en ``oraculo.espacio()``, de modo que el
    desempate por menor índice es el mismo que con el espacio completo.
    ``max_brazos`` se queda con los primeros brazos en ese orden (solo para medir
    tiempos con |C| variable).
    """

    def __init__(self, datos="curso", rutas_cache=None, max_brazos=None):
        self.nombre = "cache"
        self.datos = datos
        ruta_datos = DATOS if datos == "curso" else DATOS_PROPIOS
        if rutas_cache is None:
            rutas_cache = ([CACHE] if datos == "curso" else []) + [CACHE_AMPLIADA[datos]]
        rutas_cache = [Path(r) for r in rutas_cache if Path(r).exists()]
        if not rutas_cache:
            raise FileNotFoundError(f"no hay caché para los datos '{datos}'; "
                                    "se genera con entrega2/colab_ampliar_cache.ipynb")
        self.ids = ids_busqueda(ruta_datos)
        self.n_instancias = len(self.ids)
        self.rutas_cache = [str(r.relative_to(RAIZ)) for r in rutas_cache]
        por_config = {}
        for ruta in rutas_cache:
            cache = json.load(gzip.open(ruta, "rt", encoding="utf-8"))
            for clave, valor in cache.items():
                modelo, huella, iid, semilla = clave.split("|")
                if modelo == MODELO and semilla == SEMILLA_CACHE:
                    por_config.setdefault(huella, {})[iid] = int(valor[0])
        # Se reconstruye la huella de cada una de las 32 768 configuraciones con la
        # misma fórmula que oraculo._id_config, sin importar oraculo.py.
        brazos = []
        for i in range(8 ** len(RANURAS)):
            c = config_de_tupla(tupla_de_indice(i))
            h = hashlib.md5(json.dumps(c, sort_keys=True).encode()).hexdigest()[:8]
            resp = por_config.get(h)
            if resp and all(iid in resp for iid in self.ids):
                m = sum(1 << j for j, iid in enumerate(self.ids) if resp[iid] == 1)
                brazos.append((i, m))
        self.configs_en_cache = len(por_config)
        if max_brazos is not None:
            brazos = brazos[:max_brazos]
        self.indice_espacio = [i for i, _ in brazos]
        self.mascaras = [m for _, m in brazos]
        self.K = len(brazos)
        self._prec = [_popcount(m) / self.n_instancias for m in self.mascaras]

    def recompensa(self, i, j):
        return (self.mascaras[i] >> j) & 1

    def precisiones(self):
        return self._prec

    def precision(self, i):
        return self._prec[i]

    def mejor(self):
        # Mayor precisión real; empate, menor índice.
        return max(range(self.K), key=lambda i: (self._prec[i], -i))

    def config(self, i):
        return config_de_tupla(tupla_de_indice(self.indice_espacio[i]))


def crear(datos="curso", **kw):
    return OraculoCache(datos=datos, **kw)
