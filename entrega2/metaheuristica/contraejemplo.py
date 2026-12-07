"""Contraejemplo real para la búsqueda local por coordenadas (datos de Qwen3-1.7B).

Uso, desde la raíz del repositorio:

    python entrega2/metaheuristica/contraejemplo.py

Parte 1 · el patrón (A1, B1). Ranura A = formato y ranura B = estilo, con las
demás fijas en rol 1, estrategia 2 y cierre 1. Las cuatro configuraciones tienen
respuestas reales:

    (A1, B1) = formato 0, estilo 3   15 %
    (A2, B1) = formato 3, estilo 3   15 %   (empate: la E1 conserva la vigente)
    (A1, B2) = formato 0, estilo 5   11 %   (peor)
    (A2, B2) = formato 3, estilo 5   18 %   (la mejor de las 150)

Se ejecuta ascenso_por_coordenadas de la E1, sin modificarlo, restringido a esas
opciones: parte de (A1, B1) y se queda ahí con 15 %. Después, el recocido
simulado desde el mismo punto y en el mismo subespacio llega a 18 %.

Parte 2 · óptimo local con la vecindad completa. (1, 4, 0, 5, 0), donde termina
el reinicio 1 de la E1 con 16 %, tiene respuestas reales para sus 35 vecinos
(5 ranuras × 7 opciones) y ninguno es mejor. Se mide cuántas veces, en 100
semillas, el recocido sale de ahí y llega al 18 %.

Guarda las trazas y el resumen en entrega2/evidencias/metaheuristica/.
"""

import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaheuristica.cargar_e1 import entorno_e1  # noqa: E402
from metaheuristica.comun_salida import EVIDENCIAS, guardar_json, guardar_traza_recocido, tx  # noqa: E402
from metaheuristica.espacio_real import RANURAS, OraculoReal, a_config, a_tupla  # noqa: E402
from metaheuristica.recocido import recocido  # noqa: E402

A1B1 = (1, 2, 0, 3, 1)
SUBESPACIO = {"rol": [1], "estrategia": [2], "formato": [0, 3], "estilo": [3, 5], "cierre": [1]}
OPTIMO_LOCAL = (1, 4, 0, 5, 0)
SEMILLA = 1


def main():
    o = OraculoReal()
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    print("Parte 1 · patrón (A1, B1) con A = formato y B = estilo (rol 1, estrategia 2, cierre 1)")
    tabla = {}
    for f in SUBESPACIO["formato"]:
        for e in SUBESPACIO["estilo"]:
            t = (1, 2, f, e, 1)
            tabla[t] = o.precision(t)
            print(f"  formato {f}, estilo {e}  {tx(t)}  {tabla[t]:.0%}")

    e1 = entorno_e1(o, opciones=SUBESPACIO)
    final, p_final = e1["ascenso_por_coordenadas"](a_config(A1B1), 1)
    pasos_e1 = [{"consulta": f["consulta"], "pasada": f["pasada"], "ranura": f["ranura"],
                 "opcion": f["opcion"], "config": list(a_tupla(f["config"])), "precision": f["precision"]}
                for f in e1["registro"]]
    print(f"\n  búsqueda local de la E1 (sin modificar) desde {tx(A1B1)}:")
    for p in pasos_e1:
        print(f"    consulta {p['consulta']}  pasada {p['pasada']}  {p['ranura']:>8}={p['opcion']}  "
              f"{tx(p['config'])}  {p['precision']:.0%}")
    print(f"  → termina en {tx(a_tupla(final))} con {p_final:.0%}")

    rec = recocido(o, A1B1, SEMILLA, opciones=SUBESPACIO, pasos=20)
    guardar_traza_recocido(EVIDENCIAS / "contraejemplo_recocido_A1B1.csv", rec)
    print(f"\n  recocido simulado desde {tx(A1B1)} (semilla {SEMILLA}), primeros pasos:")
    for p in rec["traza"][:6]:
        if p["paso"] == 0:
            continue
        print(f"    paso {p['paso']}  T = {p['T']:.4f}  vecino {tx(p['vecino'])} {p['p_vecino']:.0%}  "
              f"Δ = {p['delta']:+.2f}  P(aceptar) = {p['prob']:.2f}  {'acepta' if p['acepta'] else 'rechaza'}"
              f"  → actual {tx(p['actual'])}")
    print(f"  → mejor {tx(rec['mejor'])} con {rec['p_mejor']:.0%}")

    print(f"\nParte 2 · {tx(OPTIMO_LOCAL)}, final del reinicio 1 de la E1")
    vecinos = o.vecinos(OPTIMO_LOCAL)
    mejores = [v for v in vecinos if o.precision(v) > o.precision(OPTIMO_LOCAL)]
    print(f"  precisión {o.precision(OPTIMO_LOCAL):.0%} · vecinos con respuesta real: {len(vecinos)} de 35 · "
          f"vecinos mejores: {len(mejores)} · mejor vecino: {max(o.precision(v) for v in vecinos):.0%}")
    corridas = [recocido(o, OPTIMO_LOCAL, s) for s in range(100)]
    llega = sum(r["p_mejor"] == 0.18 for r in corridas)
    sale = sum(r["p_mejor"] > o.precision(OPTIMO_LOCAL) for r in corridas)
    print(f"  recocido, 100 semillas (0 a 99): supera el 16 % en {sale}, llega al 18 % en {llega}; "
          f"precisión media {statistics.mean(r['p_mejor'] for r in corridas):.1%}")

    guardar_json(EVIDENCIAS / "contraejemplo.json", {
        "parte1": {"subespacio": SUBESPACIO, "inicio": list(A1B1),
                   "precisiones": {tx(t): p for t, p in tabla.items()},
                   "busqueda_local_e1": {"pasos": pasos_e1, "final": list(a_tupla(final)), "precision": p_final},
                   "recocido": {"semilla": SEMILLA, "mejor": list(rec["mejor"]), "precision": rec["p_mejor"],
                                "traza": "contraejemplo_recocido_A1B1.csv"}},
        "parte2": {"configuracion": list(OPTIMO_LOCAL), "precision": o.precision(OPTIMO_LOCAL),
                   "vecinos_reales": len(vecinos),
                   "vecinos": {tx(v): o.precision(v) for v in vecinos},
                   "recocido_100_semillas": {"supera_16": sale, "llega_18": llega,
                                             "mejores": [r["p_mejor"] for r in corridas]}},
    })
    print("\nresumen guardado en entrega2/evidencias/metaheuristica/contraejemplo.json")


if __name__ == "__main__":
    main()
