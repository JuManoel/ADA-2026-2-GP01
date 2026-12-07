"""Sensibilidad de la eliminación sucesiva al radio de confianza.

Uso, desde la raíz del repositorio:

    python entrega2/experimento_eliminacion.py                  # datos del curso
    python entrega2/experimento_eliminacion.py --datos propios  # cuando exista su caché

El radio de la eliminación sucesiva es r_n = escala · sqrt(ln(2·K·B/δ) / (2·n)).
Con escala = 1 (Hoeffding, confianza 1 − δ) el mejor brazo no se elimina nunca,
pero el radio es tan grande que, con los presupuestos del experimento principal,
no elimina ningún brazo. Aquí se varía la escala y se agregan presupuestos más
grandes (m hasta 1 000 consultas por brazo) para ver cuándo empieza a eliminar y
cuánto cuesta en calidad. Una escala menor que 1 pierde la garantía.

Para cada (escala, B) se hacen 100 repeticiones con las semillas 0 a 99 (las mismas
del experimento principal). Guarda en entrega2/evidencias/:
  eliminacion_escala_<oraculo>.csv   una fila por (escala, B)
  eliminacion_escala_<oraculo>.png   precisión del ganador y consultas gastadas contra B
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.eliminacion_sucesiva import eliminacion_sucesiva  # noqa: E402
from bandidos.oraculos import crear  # noqa: E402
from bandidos.reparto_uniforme import reparto_uniforme  # noqa: E402

EVIDENCIAS = AQUI / "evidencias"
ESCALAS = [1.0, 0.5, 0.35, 0.25, 0.15]
M_REJILLA = [1, 2, 5, 10, 40, 200, 1000]


def graficar(filas, oraculo, mejor, ruta):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150)
    colores = ["#2a9d5c", "#4c78a8", "#8e5ea2", "#e08a1e", "#d1495b"]
    for color, escala in zip(colores, ESCALAS):
        sub = [f for f in filas if f["algoritmo"] == f"eliminacion_c{escala:g}"]
        etiqueta = f"escala {escala:g}" + (" (Hoeffding)" if escala == 1.0 else "")
        ejes[0].errorbar([f["B"] for f in sub], [100 * f["precision_media"] for f in sub],
                         yerr=[100 * f["precision_desviacion"] for f in sub], color=color, marker="o",
                         capsize=2, linewidth=1, label=etiqueta)
        ejes[1].plot([f["B"] for f in sub], [100 * f["consultas_medias"] / f["B"] for f in sub],
                     color=color, marker="o", label=etiqueta)
    sub = [f for f in filas if f["algoritmo"] == "uniforme"]
    ejes[0].plot([f["B"] for f in sub], [100 * f["precision_media"] for f in sub], "k--", linewidth=1,
                 label="reparto uniforme")
    ejes[0].axhline(100 * mejor, color="#555555", linestyle=":", linewidth=1,
                    label=f"mejor configuración ({mejor:.0%})")
    ejes[0].set_ylabel("Precisión en búsqueda del ganador (%)")
    ejes[1].set_ylabel("Consultas gastadas (% de B)")
    ejes[1].set_ylim(0, 105)
    for ax in ejes:
        ax.set_xscale("log")
        ax.set_xlabel("Presupuesto B (consultas, escala log)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.suptitle(f"Eliminación sucesiva según la escala del radio · caché real de Qwen3-1.7B ({oraculo.datos}), "
                 f"K = {oraculo.K} · {filas[0]['repeticiones']} repeticiones", fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta)
    print(f"gráfica guardada en {ruta.relative_to(AQUI.parent)}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datos", choices=["curso", "propios"], default="curso")
    ap.add_argument("--repeticiones", type=int, default=100)
    ap.add_argument("--m", type=float, nargs="+", default=M_REJILLA,
                    help="consultas promedio por brazo; B = floor(m·K)")
    ap.add_argument("--delta", type=float, default=0.05)
    a = ap.parse_args(argv)

    oraculo = crear(a.datos)
    prec = oraculo.precisiones()
    mejor = oraculo.mejor()
    EVIDENCIAS.mkdir(parents=True, exist_ok=True)
    presupuestos = [int(m * oraculo.K) for m in a.m]
    print(f"caché real de Qwen3-1.7B ({', '.join(oraculo.rutas_cache)}), K = {oraculo.K}, B = {presupuestos}, "
          f"{a.repeticiones} repeticiones, δ = {a.delta}")

    configuraciones = [("uniforme", lambda B, r: reparto_uniforme(oraculo, B, r))]
    for escala in ESCALAS:
        configuraciones.append((f"eliminacion_c{escala:g}",
                                lambda B, r, e=escala: eliminacion_sucesiva(oraculo, B, r, delta=a.delta, escala=e)))
    filas = []
    for B in presupuestos:
        for nombre, f in configuraciones:
            t0 = time.perf_counter()
            res = [f(B, r) for r in range(a.repeticiones)]
            p = [prec[x.elegido] for x in res]
            fila = {
                "algoritmo": nombre, "escala": "" if nombre == "uniforme" else nombre.split("_c")[1],
                "B": B, "m": round(B / oraculo.K, 4), "repeticiones": a.repeticiones,
                "precision_media": statistics.mean(p), "precision_desviacion": statistics.stdev(p),
                "tasa_acierto": statistics.mean(x.elegido == mejor for x in res),
                "consultas_medias": statistics.mean(x.consultas for x in res),
                "brazos_activos_final": statistics.mean(x.extra["activos_final"] for x in res) if res[0].extra else oraculo.K,
                "repeticiones_que_eliminan": sum(1 for x in res if x.extra and x.extra["primera_eliminacion"]) if res[0].extra else 0,
                "mejor_eliminado": sum(1 for x in res if x.extra and any(
                    mejor in caidos for _, _, caidos in x.extra["eliminaciones"])),
            }
            filas.append(fila)
            print(f"  B = {B:>7} {nombre:>18}: precisión {fila['precision_media']:6.1%} ± {fila['precision_desviacion']:5.1%}"
                  f" · consultas {fila['consultas_medias']:9.1f} ({fila['consultas_medias'] / B:5.1%} de B)"
                  f" · activos al final {fila['brazos_activos_final']:6.1f}"
                  f" · eliminan {fila['repeticiones_que_eliminan']:>3} de {a.repeticiones}"
                  f" · descartan a la mejor {fila['mejor_eliminado']:>3}"
                  f" · {time.perf_counter() - t0:5.1f} s")

    ruta = EVIDENCIAS / f"eliminacion_escala_cache_{a.datos}.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(filas[0]))
        w.writeheader()
        for d in filas:
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in d.items()})
    print(f"tabla guardada en {ruta.relative_to(AQUI.parent)}")
    graficar(filas, oraculo, prec[mejor], ruta.with_suffix(".png"))


if __name__ == "__main__":
    main()
