"""Recocido simulado contra la búsqueda local, desde las 150 configuraciones reales.

Uso, desde la raíz del repositorio:

    python entrega2/metaheuristica/experimento_recocido.py

Para cada una de las 150 configuraciones con respuestas reales como punto de
partida: una búsqueda local restringida (determinista) y 10 recocidos con
semillas 0 a 9. Además reproduce la búsqueda completa de la E1 (3 reinicios,
con poda) ejecutando su código sin modificarlo sobre la caché real.

Guarda en entrega2/evidencias/metaheuristica/:
  experimento_corridas.csv   una fila por corrida
  experimento_resumen.json   medias, desviaciones y conteos
  experimento_recocido.png   distribución de la precisión final de cada método
  reproduccion_e1.json       resultado de la E1 re-ejecutada desde la caché
"""

import csv
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from metaheuristica.cargar_e1 import entorno_e1  # noqa: E402
from metaheuristica.comun_salida import EVIDENCIAS, guardar_json, tx  # noqa: E402
from metaheuristica.espacio_real import OraculoReal, a_tupla  # noqa: E402
from metaheuristica.recocido import ALFA, PASOS, T0, local_restringida, recocido  # noqa: E402

SEMILLAS = range(10)


def main():
    o = OraculoReal()
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    mejor_global = max(o.precision(t) for t in o.reales)

    e1 = entorno_e1(OraculoReal(), con_reinicios=True)
    rep = {"mejor_config": list(a_tupla(e1["MEJOR_CONFIG"])), "precision": e1["MEJOR_PRECISION"],
           "configuraciones_evaluadas": len(e1["registro"]), "podas": len(e1["podas"]),
           "consultas": e1["oraculo"].consultas,
           "reinicios": [{"inicial": list(a_tupla(r["inicial"])), "final": list(a_tupla(r["config"])),
                          "precision": r["precision"]} for r in e1["reinicios"]]}
    guardar_json(EVIDENCIAS / "reproduccion_e1.json", rep)
    print(f"E1 re-ejecutada sin modificar sobre la caché real: {tx(rep['mejor_config'])} con "
          f"{rep['precision']:.0%}, {rep['configuraciones_evaluadas']} configuraciones, {rep['podas']} podas")

    t0 = time.perf_counter()
    filas = []
    for inicio in sorted(o.reales):
        loc = local_restringida(o, inicio)
        filas.append({"metodo": "local", "inicio": tx(inicio), "p_inicio": o.precision(inicio), "semilla": "",
                      "mejor": tx(loc["mejor"]), "p_mejor": loc["p_mejor"], "evaluadas": loc["evaluadas"],
                      "consultas": loc["consultas"], "segundos": round(loc["segundos"], 5)})
        for s in SEMILLAS:
            rec = recocido(o, inicio, s)
            filas.append({"metodo": "recocido", "inicio": tx(inicio), "p_inicio": o.precision(inicio),
                          "semilla": s, "mejor": tx(rec["mejor"]), "p_mejor": rec["p_mejor"],
                          "evaluadas": rec["evaluadas"], "consultas": rec["consultas"],
                          "segundos": round(rec["segundos"], 5)})
    print(f"{len(filas)} corridas en {time.perf_counter() - t0:.1f} s")

    with open(EVIDENCIAS / "experimento_corridas.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    loc = {f["inicio"]: f["p_mejor"] for f in filas if f["metodo"] == "local"}
    resumen = {"parametros_recocido": {"T0": T0, "alfa": ALFA, "pasos": PASOS, "semillas": list(SEMILLAS)},
               "configuraciones_reales": len(o.reales), "mejor_real": mejor_global}
    for m in ("local", "recocido"):
        sub = [f for f in filas if f["metodo"] == m]
        p = [f["p_mejor"] for f in sub]
        resumen[m] = {"corridas": len(sub), "precision_media": statistics.mean(p),
                      "precision_desviacion": statistics.stdev(p),
                      "llega_a_la_mejor": sum(x == mejor_global for x in p) / len(p),
                      "evaluadas_media": statistics.mean(f["evaluadas"] for f in sub),
                      "consultas_media": statistics.mean(f["consultas"] for f in sub),
                      "segundos_media": statistics.mean(f["segundos"] for f in sub)}
    recs = [f for f in filas if f["metodo"] == "recocido"]
    resumen["recocido_vs_local"] = dict(Counter(
        "mejor" if f["p_mejor"] > loc[f["inicio"]] else "igual" if f["p_mejor"] == loc[f["inicio"]] else "peor"
        for f in recs))
    guardar_json(EVIDENCIAS / "experimento_resumen.json", resumen)
    for m in ("local", "recocido"):
        r = resumen[m]
        print(f"{m:>9}: precisión {r['precision_media']:.1%} ± {r['precision_desviacion']:.1%} · "
              f"llega al {mejor_global:.0%} en {r['llega_a_la_mejor']:.0%} · "
              f"{r['evaluadas_media']:.1f} configuraciones ({r['consultas_media']:.0f} consultas)")
    print(f"recocido frente a la búsqueda local desde el mismo inicio: {resumen['recocido_vs_local']}")
    graficar(filas, mejor_global)


def graficar(filas, mejor_global):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    valores = sorted({round(f["p_mejor"], 2) for f in filas})
    fig, ax = plt.subplots(figsize=(7, 4), dpi=150)
    ancho = 0.0035
    for desp, m, color, nombre in ((-ancho / 2, "local", "#1f6fb4", "Búsqueda local (150 inicios)"),
                                   (ancho / 2, "recocido", "#d1495b", "Recocido (150 inicios × 10 semillas)")):
        sub = [round(f["p_mejor"], 2) for f in filas if f["metodo"] == m]
        c = Counter(sub)
        ax.bar([v + desp for v in valores], [100 * c[v] / len(sub) for v in valores], width=ancho,
               color=color, label=nombre)
    ax.set_xticks(valores)
    ax.set_xticklabels([f"{100 * v:.0f}" for v in valores])
    ax.set_xlabel("Precisión en búsqueda de la mejor configuración encontrada (%)")
    ax.set_ylabel("Corridas (%)")
    ax.set_title(f"Recocido simulado contra búsqueda local · 150 configuraciones reales de Qwen3-1.7B\n"
                 f"(la mejor real es {100 * mejor_global:.0f} %)", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(EVIDENCIAS / "experimento_recocido.png")
    print("gráfica guardada en entrega2/evidencias/metaheuristica/experimento_recocido.png")


if __name__ == "__main__":
    main()
