"""Reparto uniforme, UCB1 y eliminación sucesiva con los mismos presupuestos B y 100 repeticiones.

Uso, desde la raíz del repositorio:

    python entrega2/experimento_comparacion.py                    # datos del curso
    python entrega2/experimento_comparacion.py --datos propios    # cuando exista su caché

La rejilla de presupuestos es B = floor(m·K) con m en {0.1, 0.5, 1, 2, 5, 10}. Con
la caché real (K = 150) da B = 15, 75, 150, 300, 750 y 1 500. La repetición r usa
la semilla r (0 a 99) en todos los algoritmos, así que todos sortean el mismo
orden de brazos.

Algoritmos: reparto uniforme (línea base), UCB1, eliminación sucesiva con el radio
de confianza de Hoeffding (escala 1, con garantía) y la variante práctica con el
radio multiplicado por ESCALA_PRACTICA (elimina antes y pierde la garantía). Esa
escala se escogió mirando el barrido de experimento_eliminacion.py sobre las mismas
100 instancias de búsqueda, así que su resultado es optimista (sesgo de selección).

Guarda en entrega2/evidencias/:
  comparacion_<oraculo>_repeticiones.csv   una fila por (algoritmo, B, repetición)
  comparacion_<oraculo>_resumen.csv        media y desviación por (algoritmo, B)
  comparacion_<oraculo>.png                gráfica de precisión contra B
"""

import argparse
import csv
import functools
import statistics
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.eliminacion_sucesiva import eliminacion_sucesiva  # noqa: E402
from bandidos.oraculos import crear  # noqa: E402
from bandidos.reparto_uniforme import reparto_uniforme  # noqa: E402
from bandidos.ucb1 import ucb1  # noqa: E402

EVIDENCIAS = AQUI / "evidencias"
M_REJILLA = [0.1, 0.5, 1, 2, 5, 10]
ESCALA_PRACTICA = 0.25
ALGORITMOS = [("uniforme", reparto_uniforme), ("ucb1", ucb1),
              ("eliminacion", eliminacion_sucesiva),
              (f"eliminacion_c{ESCALA_PRACTICA:g}",
               functools.partial(eliminacion_sucesiva, escala=ESCALA_PRACTICA))]


def graficar(resumen, oraculo, mejor, ruta):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    estilos = {"uniforme": ("#1f6fb4", "o", "Reparto uniforme"), "ucb1": ("#d1495b", "s", "UCB1"),
               "eliminacion": ("#2a9d5c", "^", "Eliminación sucesiva (radio de Hoeffding)"),
               f"eliminacion_c{ESCALA_PRACTICA:g}": ("#e08a1e", "D", f"Eliminación sucesiva, radio × {ESCALA_PRACTICA:g} (práctica)")}
    desplazamiento = {"uniforme": 0.94, "ucb1": 0.98, "eliminacion": 1.02,   # para que no se tapen los puntos
                      f"eliminacion_c{ESCALA_PRACTICA:g}": 1.06}
    for alg, (color, marca, etiqueta) in estilos.items():
        filas = [f for f in resumen if f["algoritmo"] == alg]
        ax.errorbar([f["B"] * desplazamiento[alg] for f in filas], [100 * f["precision_media"] for f in filas],
                    yerr=[100 * f["precision_desviacion"] for f in filas], color=color, marker=marca,
                    capsize=3, label=etiqueta)
    ax.axhline(100 * mejor, color="#555555", linestyle="--", linewidth=1,
               label=f"mejor configuración ({mejor:.0%})")
    media = 100 * statistics.mean(oraculo.precisiones())
    ax.axhline(media, color="#999999", linestyle=":", linewidth=1, label=f"configuración al azar ({media:.1f} %)")
    ax.set_xscale("log")
    ax.set_xlabel("Presupuesto B (consultas configuración-instancia, escala log)")
    ax.set_ylabel("Precisión en búsqueda del ganador (%)")
    ax.set_title(f"Reparto uniforme, UCB1 y eliminación sucesiva · caché real de Qwen3-1.7B ({oraculo.datos}), K = {oraculo.K}\n"
                 f"media ± desviación estándar sobre {resumen[0]['repeticiones']} repeticiones", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta)
    print(f"gráfica guardada en {ruta.relative_to(AQUI.parent)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", choices=["curso", "propios"], default="curso",
                    help="instancias de búsqueda del oráculo de caché")
    ap.add_argument("--repeticiones", type=int, default=100)
    ap.add_argument("--m", type=float, nargs="+", default=M_REJILLA,
                    help="consultas promedio por brazo; B = floor(m·K)")
    a = ap.parse_args(argv)

    oraculo = crear(a.datos)
    prec = oraculo.precisiones()
    mejor = oraculo.mejor()
    carpeta, etiqueta = EVIDENCIAS, f"cache_{a.datos}"
    carpeta.mkdir(parents=True, exist_ok=True)
    presupuestos = [int(m * oraculo.K) for m in a.m]
    print(f"caché real de Qwen3-1.7B ({', '.join(oraculo.rutas_cache)}), K = {oraculo.K}, B = {presupuestos}, {a.repeticiones} repeticiones")

    filas, resumen = [], []
    for B in presupuestos:
        for nombre, f in ALGORITMOS:
            t0 = time.perf_counter()
            bloque = []
            for r in range(a.repeticiones):
                res = f(oraculo, B, r)
                assert res.consultas <= B
                if nombre in ("uniforme", "ucb1"):
                    assert res.consultas == B
                bloque.append({
                    "algoritmo": nombre, "B": B, "m": round(B / oraculo.K, 4), "repeticion": r, "semilla": r,
                    "brazo": res.elegido, "precision_busqueda": prec[res.elegido],
                    "media_empirica": round(res.media_empirica, 6), "tiradas_elegido": res.tiradas_elegido,
                    "acierta_mejor": int(res.elegido == mejor),
                    "arrepentimiento": round(prec[mejor] - prec[res.elegido], 6),
                    "consultas": res.consultas, "segundos": round(res.segundos, 5),
                })
            filas += bloque
            p = [x["precision_busqueda"] for x in bloque]
            resumen.append({
                "algoritmo": nombre, "B": B, "m": round(B / oraculo.K, 4), "repeticiones": a.repeticiones,
                "precision_media": statistics.mean(p), "precision_desviacion": statistics.stdev(p),
                "tasa_acierto": statistics.mean(x["acierta_mejor"] for x in bloque),
                "media_empirica_ganador": statistics.mean(x["media_empirica"] for x in bloque),
                "consultas_medias": statistics.mean(x["consultas"] for x in bloque),
                "segundos_medios": statistics.mean(x["segundos"] for x in bloque),
            })
            s = resumen[-1]
            print(f"  B = {B:>7} {nombre:>8}: precisión {s['precision_media']:6.1%} ± {s['precision_desviacion']:5.1%}"
                  f" · aciertan la mejor {s['tasa_acierto']:4.0%} · media empírica del ganador "
                  f"{s['media_empirica_ganador']:.2f} · {time.perf_counter() - t0:5.1f} s")

    base = carpeta / f"comparacion_{etiqueta}"
    for sufijo, datos in (("_repeticiones.csv", filas), ("_resumen.csv", resumen)):
        with open(str(base) + sufijo, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(datos[0]))
            w.writeheader()
            for d in datos:
                w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})
    print(f"tablas guardadas en {base.relative_to(AQUI.parent)}_repeticiones.csv y _resumen.csv")
    graficar(resumen, oraculo, prec[mejor], Path(str(base) + ".png"))


if __name__ == "__main__":
    main()
