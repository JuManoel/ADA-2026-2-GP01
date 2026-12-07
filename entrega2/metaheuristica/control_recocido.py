"""Control del recocido simulado con datos reales (una ejecución, semilla fija).

Uso, desde la raíz del repositorio:

    python entrega2/metaheuristica/control_recocido.py --inicial 1,4,0,5,0 --semilla 1

Imprime la mejor configuración, su precisión real, las configuraciones evaluadas,
las consultas y el tiempo, y lo compara con la búsqueda local restringida desde
el mismo punto. Guarda en entrega2/evidencias/metaheuristica/ la traza paso a
paso (CSV) y el resultado (JSON).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaheuristica.comun_salida import (EVIDENCIAS, guardar_json, guardar_traza_local,  # noqa: E402
                                         guardar_traza_recocido, resumen, tx)
from metaheuristica.espacio_real import OraculoReal  # noqa: E402
from metaheuristica.recocido import ALFA, PASOS, T0, local_restringida, recocido  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inicial", default="1,4,0,5,0", help="índices rol,estrategia,formato,estilo,cierre")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--T0", type=float, default=T0)
    ap.add_argument("--alfa", type=float, default=ALFA)
    ap.add_argument("--pasos", type=int, default=PASOS)
    a = ap.parse_args(argv)

    o = OraculoReal()
    inicial = tuple(int(x) for x in a.inicial.split(","))
    if inicial not in o.reales:
        ap.error(f"{inicial} no tiene respuestas reales en la caché; hay {len(o.reales)} configuraciones reales")
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    print(f"datos reales: {len(o.reales)} configuraciones con las 100 instancias de búsqueda (Qwen3-1.7B)")
    print(f"inicio {tx(inicial)} con {o.precision(inicial):.0%} · semilla {a.semilla} · "
          f"T0 = {a.T0}, α = {a.alfa}, {a.pasos} pasos")

    rec = recocido(o, inicial, a.semilla, a.T0, a.alfa, a.pasos)
    loc = local_restringida(o, inicial)
    for nombre, r in (("recocido simulado", rec), ("búsqueda local", loc)):
        print(f"\n{nombre}:")
        print(f"  mejor configuración     {tx(r['mejor'])}, temperatura 0.0")
        print(f"  precisión en búsqueda   {r['p_mejor']:.0%} (real, sobre las 100 instancias)")
        print(f"  configuraciones         {r['evaluadas']} evaluadas · {r['consultas']} consultas")
        print(f"  tiempo                  {r['segundos']:.4f} s")

    base = f"{'-'.join(map(str, inicial))}_s{a.semilla}"
    guardar_traza_recocido(EVIDENCIAS / f"traza_recocido_{base}.csv", rec)
    guardar_traza_local(EVIDENCIAS / f"traza_local_{'-'.join(map(str, inicial))}.csv", loc)
    guardar_json(EVIDENCIAS / f"control_recocido_{base}.json",
                 {"parametros": {"T0": a.T0, "alfa": a.alfa, "pasos": a.pasos},
                  "recocido": resumen(rec), "local": resumen(loc)})
    print(f"\ntrazas y resultado guardados en entrega2/evidencias/metaheuristica/ ({base})")


if __name__ == "__main__":
    main()
