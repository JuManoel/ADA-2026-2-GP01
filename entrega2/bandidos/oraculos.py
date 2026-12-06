"""Oráculos sin GPU para los bandidos.

Los dos exponen la misma interfaz:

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
import random
import zlib
from pathlib import Path

from .espacio import RANURAS, config_de_tupla, indice_de_tupla, tupla_de_indice

RAIZ = Path(__file__).resolve().parents[2]
CACHE = RAIZ / "resultados" / "cache_oraculo.json.gz"
DATOS = RAIZ / "datos_visibles.json"
MODELO = "Qwen/Qwen3-1.7B"
SEMILLA_CACHE = "1"


def ids_busqueda(ruta=DATOS):
    """Los ids de las 100 instancias de búsqueda (nunca las 87 de validación)."""
    datos = json.load(open(ruta, encoding="utf-8"))
    return [str(x["id"]) for x in datos if x["split"] == "busqueda"]


def _popcount(x):
    return bin(x).count("1")


class OraculoSintetico:
    """Oráculo reproducible para las 8^5 = 32 768 configuraciones.

    El mundo queda fijo con ``semilla_mundo``. En cada ranura hay una opción
    limpia (no rompe nada), dos pesadas y el resto medias. Cada instancia:

    - se acierta como mucho con probabilidad ``p_base`` (algunas son imposibles
      para el modelo, como en los datos reales);
    - cada opción pesada la rompe con probabilidad ``dano_pesada`` y cada media
      con ``dano_media``, sorteado con crc32 (igual que el oráculo sintético de
      la primera entrega).

    La configuración formada por las cinco opciones limpias acierta un
    superconjunto de lo que acierta cualquier otra, así que es la mejor y su
    precisión es conocida. Con los valores por defecto la mejor queda cerca de
    35 % y la mayoría de configuraciones entre 0 % y 10 %, un rango parecido al
    del oráculo real (1 % a 18 % en la primera entrega).

    ``opciones`` < 8 genera un espacio más pequeño (opciones^5 brazos); solo se
    usa para medir tiempos en función de |C|.
    """

    def __init__(self, semilla_mundo=2026, n_instancias=100, opciones=8,
                 p_base=0.35, dano_media=0.25, dano_pesada=0.55):
        self.nombre = "sintetico"
        self.opciones = opciones
        self.K = opciones ** len(RANURAS)
        self.n_instancias = n_instancias
        self.ids = [str(j) for j in range(n_instancias)]
        rng = random.Random(semilla_mundo)

        def sorteo(*partes):
            h = zlib.crc32("|".join(str(p) for p in (semilla_mundo,) + partes).encode())
            return (h % 10_000) / 10_000

        self.base = sum(1 << j for j in range(n_instancias) if sorteo("base", j) < p_base)
        self.limpia = {}
        # mascara[r][o]: bit j en 1 si la opción o de la ranura r NO rompe la instancia j
        self.mascara = []
        todas = (1 << n_instancias) - 1
        for r in RANURAS:
            orden = list(range(opciones))
            rng.shuffle(orden)
            limpia, pesadas = orden[0], set(orden[1:3])
            self.limpia[r] = limpia
            fila = []
            for o in range(opciones):
                if o == limpia:
                    fila.append(todas)
                    continue
                dano = dano_pesada if o in pesadas else dano_media
                rotas = sum(1 << j for j in range(n_instancias) if sorteo(r, o, j) < dano)
                fila.append(todas & ~rotas)
            self.mascara.append(fila)
        # Máscara de cada brazo, calculada una vez: una tirada queda en O(1).
        self.mascaras = [self._mascara_de(i) for i in range(self.K)]
        self._prec = None

    def _mascara_de(self, i):
        m = self.base
        for r, o in enumerate(tupla_de_indice(i, self.opciones)):
            m &= self.mascara[r][o]
        return m

    def recompensa(self, i, j):
        return (self.mascaras[i] >> j) & 1

    def precisiones(self):
        """Precisión real de los K brazos (para medir la calidad, no cuenta en B)."""
        if self._prec is None:
            n = self.n_instancias
            self._prec = [_popcount(m) / n for m in self.mascaras]
        return self._prec

    def precision(self, i):
        return self.precisiones()[i]

    def mejor(self):
        t = tuple(self.limpia[r] for r in RANURAS)
        return indice_de_tupla(t, self.opciones)

    def config(self, i):
        return config_de_tupla(tupla_de_indice(i, self.opciones))


class OraculoCache:
    """Repite las respuestas reales del modelo guardadas en la caché de la E1.

    Solo hay respuestas completas (las 100 instancias de búsqueda) para 150
    configuraciones, así que con este oráculo los brazos son esas 150 y no las
    32 768. Se ordenan por su índice en ``oraculo.espacio()``, de modo que el
    desempate por menor índice es el mismo que con el espacio completo.
    """

    def __init__(self, ruta_cache=CACHE, ruta_datos=DATOS):
        self.nombre = "cache"
        self.ids = ids_busqueda(ruta_datos)
        self.n_instancias = len(self.ids)
        cache = json.load(gzip.open(ruta_cache, "rt", encoding="utf-8"))
        por_config = {}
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


def crear(nombre, **kw):
    if nombre == "sintetico":
        return OraculoSintetico(**kw)
    if nombre == "cache":
        return OraculoCache(**kw)
    raise ValueError(f"oráculo desconocido: {nombre}")
