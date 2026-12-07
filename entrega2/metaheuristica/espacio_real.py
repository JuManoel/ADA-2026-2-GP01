"""Las configuraciones con respuestas reales del modelo y su evaluación completa.

Una evaluación es la de la primera entrega: una configuración sobre las 100
instancias de búsqueda, con la respuesta real de Qwen3-1.7B (temperatura 0.0,
semilla 1) guardada en resultados/cache_oraculo.json.gz. Cuesta 100 consultas
(configuración, instancia).

Solo hay respuestas para 150 configuraciones de las 32 768. Un vecino (cambiar
una ranura a otra opción) existe en este espacio solo si tiene respuestas
reales; los demás no se evalúan ni se inventan.
"""

import gzip
import hashlib
import json
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]
CACHE = RAIZ / "resultados" / "cache_oraculo.json.gz"
DATOS = RAIZ / "datos_visibles.json"
MODELO = "Qwen/Qwen3-1.7B"
SEMILLA = 1
RANURAS = ["rol", "estrategia", "formato", "estilo", "cierre"]
TEMPERATURA = 0.0


class SinRespuestaReal(KeyError):
    """La configuración pedida no tiene respuestas reales en la caché."""


def huella(config):
    return hashlib.md5(json.dumps(config, sort_keys=True).encode()).hexdigest()[:8]


def a_config(t):
    return dict(zip(RANURAS, (int(x) for x in t)), temperatura=TEMPERATURA)


def a_tupla(config):
    return tuple(config[r] for r in RANURAS)


class Resultado:
    """Misma forma que oraculo.Resultado: precision, trazas (solo fallos) y n."""

    def __init__(self, precision, trazas, n):
        self.precision, self.trazas, self.n = precision, trazas, n

    def __repr__(self):
        return f"Resultado(precision={self.precision:.2f}, fallos={len(self.trazas)}/{self.n})"


class OraculoReal:
    """Responde como ``Oraculo.evaluar`` de la primera entrega, leyendo la caché real.

    No carga el modelo ni genera nada. Si se le pide una configuración o una
    instancia sin respuesta real, lanza ``SinRespuestaReal``. Cuenta las
    consultas (configuración, instancia) que responde.
    """

    def __init__(self, ruta_cache=CACHE, ruta_datos=DATOS):
        self.cache = json.load(gzip.open(ruta_cache, "rt", encoding="utf-8"))
        datos = json.load(open(ruta_datos, encoding="utf-8"))
        self.busqueda = [x for x in datos if x["split"] == "busqueda"]
        self.consultas = 0
        self.llamadas = 0
        # Configuraciones con las 100 instancias de búsqueda, como tuplas.
        ids = [str(x["id"]) for x in self.busqueda]
        por_huella = {}
        for clave in self.cache:
            modelo, h, iid, s = clave.split("|")
            if modelo == MODELO and s == str(SEMILLA):
                por_huella.setdefault(h, set()).add(iid)
        self.reales = set()
        for i in range(8 ** 5):
            t = tuple((i // 8 ** (4 - k)) % 8 for k in range(5))
            if por_huella.get(huella(a_config(t)), set()) >= set(ids):
                self.reales.add(t)

    def evaluar(self, config, instancias=None, semilla=SEMILLA, **_):
        instancias = self.busqueda if instancias is None else instancias
        h = huella(config)
        res = []
        for x in instancias:
            clave = f"{MODELO}|{h}|{x['id']}|{semilla}"
            if clave not in self.cache:
                raise SinRespuestaReal(f"sin respuesta real para {a_tupla(config)} en la instancia {x['id']}")
            res.append((x, self.cache[clave]))
        self.llamadas += 1
        self.consultas += len(instancias)
        trazas = [{"id": x["id"], "violo": v[1], "salida": v[2]} for x, v in res if v[0] == 0]
        return Resultado(sum(v[0] for _, v in res) / len(res), trazas, len(res))

    def precision(self, t):
        """Precisión real de la tupla t, sin contar consultas (solo para reportar)."""
        h = huella(a_config(t))
        return sum(self.cache[f"{MODELO}|{h}|{x['id']}|{SEMILLA}"][0] for x in self.busqueda) / len(self.busqueda)

    def vecinos(self, t, opciones=None):
        """Vecinos de t con respuestas reales: cambiar una ranura a otra opción.

        ``opciones`` (dict ranura -> opciones permitidas) restringe el espacio,
        por ejemplo al subespacio 2 × 2 del contraejemplo.
        """
        salida = []
        for k, r in enumerate(RANURAS):
            permitidas = range(8) if opciones is None else opciones[r]
            for o in permitidas:
                if o != t[k]:
                    v = t[:k] + (o,) + t[k + 1:]
                    if v in self.reales:
                        salida.append(v)
        return salida
