"""Contraejemplo CONSTRUIDO (A1, B1): la búsqueda local se queda en 1 y el recocido llega a 2.

Uso, desde la raíz del repositorio:

    python entrega2/metaheuristica/contraejemplo_construido.py
    python entrega2/metaheuristica/contraejemplo_construido.py --semilla 1 --T0 0.5

Los valores de la tabla están escritos a mano en tabla_construida.py, según la
indicación del monitor; no son resultados del modelo. Se usan sin cambios la
búsqueda local de la E1 (ejecutada desde su notebook) y el recocido de
recocido.py; solo cambia el oráculo, que responde con la tabla.

La temperatura inicial depende de la escala del objetivo. En la tabla, un paso
malo cuesta 0.5 de precisión (1 de 2 aciertos). Con T0 = 0.5, ese paso se acepta
al inicio con probabilidad e^-1 ≈ 0.37. Con la T0 = 0.02 del caso real
(escalada a diferencias de 1 a 5 puntos), la probabilidad sería e^-25 y el
recocido nunca saldría.

Guarda en entrega2/evidencias/metaheuristica/:
  construido_traza_recocido_s<semilla>.csv   traza paso a paso del recocido
  construido.json                            tabla, búsqueda local, recocido y conteo de semillas
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaheuristica.cargar_e1 import entorno_e1  # noqa: E402
from metaheuristica.comun_salida import EVIDENCIAS, guardar_json, guardar_traza_recocido  # noqa: E402
from metaheuristica.espacio_real import a_config, a_tupla  # noqa: E402
from metaheuristica.recocido import ALFA, recocido  # noqa: E402
from metaheuristica.tabla_construida import (A1B1, N_INSTANCIAS, OPCIONES, VALORES,  # noqa: E402
                                             OraculoTabla, nombre)

T0_TABLA = 0.5
PASOS_TABLA = 20
SEMILLAS_CONTEO = range(100)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--T0", type=float, default=T0_TABLA)
    ap.add_argument("--alfa", type=float, default=ALFA)
    ap.add_argument("--pasos", type=int, default=PASOS_TABLA)
    a = ap.parse_args(argv)
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)

    print("Contraejemplo CONSTRUIDO por el equipo (indicación del monitor); no son datos del modelo.")
    print(f"Aciertos sobre {N_INSTANCIAS} instancias:      B1   B2")
    for a_ in (0, 1):
        print(f"                                  A{a_ + 1}   {VALORES[(a_, 0)]}    {VALORES[(a_, 1)]}")

    e1 = entorno_e1(OraculoTabla(), opciones=OPCIONES)
    final, p_final = e1["ascenso_por_coordenadas"](a_config(A1B1), 1)
    pasos_e1 = [{"consulta": f["consulta"], "pasada": f["pasada"], "ranura": {"rol": "A", "estrategia": "B"}.get(f["ranura"], f["ranura"]),
                 "punto": nombre(a_tupla(f["config"])), "aciertos": f["aciertos"]} for f in e1["registro"]]
    print("\nBúsqueda local de la E1 (sin modificar) desde (A1, B1):")
    for p in pasos_e1:
        print(f"  consulta {p['consulta']}  pasada {p['pasada']}  {p['ranura']:>10}  {p['punto']}  {p['aciertos']}")
    print(f"  → se queda en {nombre(a_tupla(final))} con {round(p_final * N_INSTANCIAS)}")

    rec = recocido(OraculoTabla(), A1B1, a.semilla, t0=a.T0, alfa=a.alfa, pasos=a.pasos)
    ruta = EVIDENCIAS / f"construido_traza_recocido_s{a.semilla}.csv"
    guardar_traza_recocido(ruta, rec)
    print(f"\nRecocido desde (A1, B1), semilla {a.semilla}, T0 = {a.T0}, α = {a.alfa}:")
    for p in rec["traza"]:
        if p["paso"] == 0:
            continue
        print(f"  paso {p['paso']:>2}  T = {p['T']:.3f}  vecino {nombre(p['vecino'])} = "
              f"{round(p['p_vecino'] * N_INSTANCIAS)}  Δ = {p['delta'] * N_INSTANCIAS:+.0f}  "
              f"P(aceptar) = {p['prob']:.2f}  {'acepta' if p['acepta'] else 'rechaza'}  "
              f"→ actual {nombre(p['actual'])} = {round(p['p_actual'] * N_INSTANCIAS)}")
        if p["p_mejor"] == 1.0 and p["acepta"]:
            break
    print(f"  → mejor {nombre(rec['mejor'])} con {round(rec['p_mejor'] * N_INSTANCIAS)}")

    llegan = [s for s in SEMILLAS_CONTEO
              if recocido(OraculoTabla(), A1B1, s, t0=a.T0, alfa=a.alfa, pasos=a.pasos)["p_mejor"] == 1.0]
    from metaheuristica.recocido import T0 as T0_REAL
    llegan_t0_real = sum(recocido(OraculoTabla(), A1B1, s, t0=T0_REAL, alfa=a.alfa, pasos=a.pasos)["p_mejor"] == 1.0
                         for s in SEMILLAS_CONTEO)
    print(f"\nSemillas 0 a 99: el recocido llega a 2 en {len(llegan)} de 100 con T0 = {a.T0}; "
          f"con T0 = {T0_REAL} (la del caso real) llega en {llegan_t0_real}.")

    guardar_json(EVIDENCIAS / "construido.json", {
        "origen": "construido por el equipo según indicación del monitor; no son resultados del modelo",
        "tabla_aciertos": {"(A1, B1)": VALORES[(0, 0)], "(A2, B1)": VALORES[(1, 0)],
                           "(A1, B2)": VALORES[(0, 1)], "(A2, B2)": VALORES[(1, 1)]},
        "n_instancias": N_INSTANCIAS,
        "busqueda_local_e1": {"pasos": pasos_e1, "final": nombre(a_tupla(final)),
                              "aciertos": round(p_final * N_INSTANCIAS)},
        "recocido": {"semilla": a.semilla, "T0": a.T0, "alfa": a.alfa, "pasos": a.pasos,
                     "mejor": nombre(rec["mejor"]), "aciertos": round(rec["p_mejor"] * N_INSTANCIAS),
                     "traza": ruta.name},
        "semillas_que_llegan_a_2": {"T0": a.T0, "de_100": len(llegan), "semillas": llegan,
                                    "con_T0_del_caso_real": llegan_t0_real},
    })
    print("resumen guardado en entrega2/evidencias/metaheuristica/construido.json")


if __name__ == "__main__":
    main()
