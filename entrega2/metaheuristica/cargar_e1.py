"""Ejecuta la búsqueda local de la primera entrega sin modificarla.

Lee notebooks/01_busqueda.ipynb y ejecuta, con ``exec``, las celdas que definen
``evaluar_registrada``, ``podar`` y ``ascenso_por_coordenadas`` (y, si se pide,
la celda de reinicios). En lugar del oráculo con GPU se inyecta ``OraculoReal``,
que devuelve las respuestas reales guardadas en la caché. Es el mismo mecanismo
que usa pruebas/prueba_busqueda_simulada.py, pero con datos reales.
"""

import json
import random
import time
from collections import Counter
from pathlib import Path

from .espacio_real import RANURAS, TEMPERATURA, OraculoReal

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "01_busqueda.ipynb"
MARCAS_FUNCIONES = ("def evaluar_registrada", "def podar")
MARCA_REINICIOS = "iniciales = ["


def celdas():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for c in nb["cells"]:
        if c["cell_type"] == "code":
            yield c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def entorno_e1(oraculo=None, opciones=None, con_reinicios=False, silencioso=True):
    """Entorno con las funciones de la E1 definidas sobre el oráculo real.

    ``opciones`` (dict ranura -> lista) reemplaza las 8 opciones por ranura,
    para restringir la búsqueda a un subespacio con respuestas reales. Los
    parámetros son los de la primera entrega (sección 2 del notebook).
    """
    oraculo = oraculo or OraculoReal()
    e = {
        "oraculo": oraculo, "INSTANCIAS": oraculo.busqueda, "RANURAS": RANURAS,
        "OPCIONES": opciones or {r: list(range(8)) for r in RANURAS},
        "SEMILLA": 1, "MAX_PASADAS": 3, "N_REINICIOS": 3, "UMBRAL_PODA": 3,
        "CONTEXTOS_PODA": 2, "MIN_VIVAS": 4, "TEMPERATURA": TEMPERATURA,
        "curva": lambda h: None, "random": random, "time": time, "Counter": Counter,
    }
    if silencioso:
        e["print"] = lambda *a, **k: None
    marcas = MARCAS_FUNCIONES + ((MARCA_REINICIOS,) if con_reinicios else ())
    for src in celdas():
        if any(m in src for m in marcas):
            exec(compile(src, str(NOTEBOOK), "exec"), e)
    return e
