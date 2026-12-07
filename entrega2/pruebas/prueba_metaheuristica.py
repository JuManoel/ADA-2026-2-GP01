"""Pruebas del recocido simulado y del contraejemplo, solo con datos reales.

Uso, desde la raíz del repositorio:

    python entrega2/pruebas/prueba_metaheuristica.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaheuristica.cargar_e1 import entorno_e1  # noqa: E402
from metaheuristica.espacio_real import OraculoReal, SinRespuestaReal, a_config, a_tupla  # noqa: E402
from metaheuristica.recocido import local_restringida, recocido  # noqa: E402
from metaheuristica.tabla_construida import A1B1, OPCIONES, OraculoTabla  # noqa: E402

SUB = {"rol": [1], "estrategia": [2], "formato": [0, 3], "estilo": [3, 5], "cierre": [1]}


def main():
    o = OraculoReal()
    e1 = entorno_e1(OraculoReal(), con_reinicios=True)
    ce = entorno_e1(OraculoReal(), opciones=SUB)
    final_ce, p_ce = ce["ascenso_por_coordenadas"](a_config((1, 2, 0, 3, 1)), 1)
    r1 = recocido(o, (1, 4, 0, 5, 0), 44)
    r2 = recocido(o, (1, 4, 0, 5, 0), 44)
    try:
        o.evaluar(a_config((0, 0, 0, 0, 7)))
        rechaza_inventados = False
    except SinRespuestaReal:
        rechaza_inventados = True

    tc = entorno_e1(OraculoTabla(), opciones=OPCIONES)
    final_tc, p_tc = tc["ascenso_por_coordenadas"](a_config(A1B1), 1)
    rec_tc = recocido(OraculoTabla(), A1B1, 1, t0=0.5, pasos=20)
    camino = [p["p_actual"] for p in rec_tc["traza"]]

    comprobaciones = [
        ("hay 150 configuraciones con respuestas reales para las 100 instancias", len(o.reales) == 150),
        ("la E1, ejecutada sin modificar sobre la caché real, reproduce sus 140 configuraciones, "
         "20 podas y el 18 %",
         len(e1["registro"]) == 140 and len(e1["podas"]) == 20 and e1["MEJOR_PRECISION"] == 0.18
         and a_tupla(e1["MEJOR_CONFIG"]) == (1, 2, 3, 5, 1)),
        ("la búsqueda local restringida termina donde terminan los 3 reinicios de la E1",
         [local_restringida(o, t)["mejor"] for t in ((0, 0, 0, 0, 0), (2, 1, 4, 1, 7), (7, 7, 6, 3, 1))]
         == [a_tupla(r["config"]) for r in e1["reinicios"]]),
        ("contraejemplo: la búsqueda local de la E1 parte de (A1, B1) y se queda ahí con 15 %",
         a_tupla(final_ce) == (1, 2, 0, 3, 1) and p_ce == 0.15),
        ("contraejemplo: el recocido desde (A1, B1) en el mismo subespacio llega a 18 %",
         recocido(o, (1, 2, 0, 3, 1), 1, opciones=SUB, pasos=20)["p_mejor"] == 0.18),
        ("(1, 4, 0, 5, 0) tiene sus 35 vecinos con respuesta real y ninguno es mejor",
         len(o.vecinos((1, 4, 0, 5, 0))) == 35
         and all(o.precision(v) <= o.precision((1, 4, 0, 5, 0)) for v in o.vecinos((1, 4, 0, 5, 0)))),
        ("el recocido con semilla 44 sale de (1, 4, 0, 5, 0) y llega a 18 %", r1["p_mejor"] == 0.18),
        ("la misma semilla da la misma traza", r1["traza"] == r2["traza"]),
        ("consultas = configuraciones evaluadas × 100", r1["consultas"] == 100 * r1["evaluadas"]),
        ("el recocido nunca empeora su mejor configuración",
         all(p["p_mejor"] >= r1["traza"][0]["p_actual"] for p in r1["traza"])),
        ("el oráculo real rechaza configuraciones sin respuesta (no inventa valores)", rechaza_inventados),
        ("construido: la búsqueda local de la E1 parte de (A1, B1) y se queda en 1",
         a_tupla(final_tc) == A1B1 and p_tc == 0.5 and len(tc["registro"]) == 3),
        ("construido: el recocido (semilla 1, T0 = 0.5) acepta un paso malo, pasa por 0 y llega a 2",
         rec_tc["p_mejor"] == 1.0 and 0.0 in camino and camino.index(0.0) < camino.index(1.0)),
        ("construido: con T0 = 0.02 el recocido nunca sale de (A1, B1) en 100 semillas",
         all(recocido(OraculoTabla(), A1B1, s, pasos=20)["p_mejor"] == 0.5 for s in range(100))),
    ]
    fallidas = 0
    for texto, ok in comprobaciones:
        print(("OK    " if ok else "FALLA ") + texto)
        fallidas += not ok
    print(f"\n{len(comprobaciones) - fallidas} de {len(comprobaciones)} comprobaciones correctas")
    raise SystemExit(1 if fallidas else 0)


if __name__ == "__main__":
    main()
