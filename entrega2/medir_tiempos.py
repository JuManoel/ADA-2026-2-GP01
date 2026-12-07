"""Tiempo del algoritmo contra el tamaño de la entrada.

Se mide el costo de los algoritmos: el oráculo de caché solo lee un bit por
consulta, así que el tiempo medido es el del algoritmo y no el de generar.

Uso, desde la raíz del repositorio:

    python entrega2/medir_tiempos.py

Dos series sobre la caché real, cada una con 6 tamaños y los tres algoritmos. El
máximo real disponible es |C| = 150 configuraciones completas (crece si se
amplía la caché con colab_ampliar_cache.ipynb):
  1. |C| = 150 fijo y m = 10, 20, 40, 80, 160, 320  (B de 1 500 a 48 000);
  2. m = 40 fijo y |C| = 25, 50, 75, 100, 125, 150 (los primeros brazos por índice).

Cada punto es la mediana de al menos 3 ejecuciones (semillas 0, 1, 2, ...); en
los tamaños pequeños se repite hasta acumular 0.5 s para que la resolución del
reloj no domine. El tiempo no incluye construir el oráculo. Se compara contra
los modelos de costo, con coeficientes ajustados por mínimos cuadrados:
  - reparto uniforme: T(|C|, m) = a·|C| + b·|C|·m, es decir O(|C|·m);
  - UCB1: T = a·|C| + b·B + c·B·D, es decir O(|C| + B·D), con D el número medio
    de grupos (valores distintos de n) que la implementación revisa por paso,
    medido en la misma corrida. UCB1 de libro, que recorre los |C| brazos en
    cada paso, costaría O(B·|C|);
  - eliminación sucesiva (radio de Hoeffding, escala 1): T = a·|C| + b·B, es decir
    O(|C| + B), porque cada ronda recorre los brazos activos una vez para tirar y
    otra para eliminar, y la suma de los activos de todas las rondas es B. Con
    escala 1 no elimina nada en estos tamaños, así que es el peor caso de su costo.

Guarda entrega2/evidencias/tiempos_cache_curso.csv y tiempos_cache_curso.png.
"""

import argparse
import csv
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.eliminacion_sucesiva import eliminacion_sucesiva  # noqa: E402
from bandidos.oraculos import OraculoCache  # noqa: E402
from bandidos.reparto_uniforme import reparto_uniforme  # noqa: E402
from bandidos.ucb1 import ucb1  # noqa: E402

EVIDENCIAS = AQUI / "evidencias"
SEMILLAS = (0, 1, 2)
ALGORITMOS = (("uniforme", reparto_uniforme), ("ucb1", ucb1), ("eliminacion", eliminacion_sucesiva))


def medir(f, oraculo, B):
    corridas, s = [], 0
    while len(corridas) < 3 or sum(r.segundos for r in corridas) < 0.5:
        corridas.append(f(oraculo, B, s))
        s += 1
    t = statistics.median(r.segundos for r in corridas)
    d = statistics.mean(r.extra["D_medio"] for r in corridas) if corridas[0].extra and "D_medio" in corridas[0].extra else 0.0
    return t, d


def terminos(alg, K, B, d):
    """Términos del modelo de costo de cada algoritmo."""
    if alg in ("uniforme", "eliminacion"):
        return [K, B]                 # a·|C| + b·|C|·m
    return [K, B, B * d]              # a·|C| + b·B + c·B·D


def minimos_cuadrados(X, y):
    """Resuelve (XᵀX) β = Xᵀy por eliminación de Gauss, sin numpy.

    Se pondera por 1/y (error relativo), para que los tamaños grandes no
    dominen el ajuste.
    """
    X = [[v / yi for v in fila] for fila, yi in zip(X, y)]
    y = [1.0] * len(y)
    k = len(X[0])
    A = [[sum(f[i] * f[j] for f in X) for j in range(k)] + [sum(f[i] * yi for f, yi in zip(X, y))]
         for i in range(k)]
    for i in range(k):
        p = max(range(i, k), key=lambda r: abs(A[r][i]))
        A[i], A[p] = A[p], A[i]
        for r in range(k):
            if r != i:
                f = A[r][i] / A[i][i]
                A[r] = [a - f * b for a, b in zip(A[r], A[i])]
    return [A[i][k] / A[i][i] for i in range(k)]


def series():
    grande = OraculoCache()
    filas = [("serie_B", grande, m) for m in (10, 20, 40, 80, 160, 320)]
    for k in (25, 50, 75, 100, 125):
        filas.append(("serie_C", OraculoCache(max_brazos=k), 40))
    filas.append(("serie_C", grande, 40))
    return grande, filas


def main():
    grande, filas = series()
    carpeta, etiqueta = EVIDENCIAS, "cache_curso"
    carpeta.mkdir(parents=True, exist_ok=True)

    datos = []
    for serie, o, m in filas:
        B = o.K * m
        for alg, f in ALGORITMOS:
            t, d = medir(f, o, B)
            datos.append({"serie": serie, "algoritmo": alg, "C": o.K, "m": m, "B": B,
                          "segundos": t, "D_medio": round(d, 2), "_x": terminos(alg, o.K, B, d)})
            print(f"{serie}  {alg:>8}  |C| = {o.K:>6}  m = {m:>2}  B = {B:>8}  {t:8.3f} s"
                  + (f"  D medio = {d:.1f}" if d else ""))

    for alg, _ in ALGORITMOS:
        sub = [x for x in datos if x["algoritmo"] == alg]
        coef = minimos_cuadrados([x["_x"] for x in sub], [x["segundos"] for x in sub])
        for x in sub:
            x["predicho"] = sum(c * v for c, v in zip(coef, x["_x"]))
            x["razon"] = x["segundos"] / x["predicho"]
        nombres = ["a (por brazo)", "b (por consulta)", "c (por consulta y grupo)"][:len(coef)]
        print(f"{alg}: " + ", ".join(f"{n} = {c:.2e} s" for n, c in zip(nombres, coef))
              + f"; medido/predicho entre {min(x['razon'] for x in sub):.2f} y {max(x['razon'] for x in sub):.2f}")
    for x in datos:
        del x["_x"]

    ruta = carpeta / f"tiempos_{etiqueta}.csv"
    with open(ruta, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(datos[0]))
        w.writeheader()
        for d in datos:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in d.items()})
    print(f"tabla guardada en {ruta.relative_to(AQUI.parent)}")
    graficar(datos, grande, carpeta / f"tiempos_{etiqueta}.png")


def graficar(datos, grande, ruta):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib no está instalado: se omite la gráfica (pip install matplotlib)")
        return
    fig, ejes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150)
    colores = {"uniforme": "#1f6fb4", "ucb1": "#d1495b", "eliminacion": "#2a9d5c"}
    nombres = {"uniforme": "Reparto uniforme", "ucb1": "UCB1", "eliminacion": "Eliminación sucesiva"}
    paneles = (("serie_B", f"B = |C|·m  (|C| = {grande.K}, m = 10 a 320)", "B"),
               ("serie_C", "|C|  (m = 40, |C| = 25 a 150)", "C"))
    fuente = "caché real de Qwen3-1.7B, 100 instancias del curso"
    for ax, (serie, xlabel, eje) in zip(ejes, paneles):
        for alg, _ in ALGORITMOS:
            sub = [x for x in datos if x["serie"] == serie and x["algoritmo"] == alg]
            xs = [x[eje] for x in sub]
            ax.plot(xs, [x["segundos"] for x in sub], "o", color=colores[alg], label=f"{nombres[alg]}, medido")
            teoria = "a·|C| + b·B + c·B·D" if alg == "ucb1" else "a·|C| + b·|C|·m"
            ax.plot(xs, [x["predicho"] for x in sub], "-", color=colores[alg], alpha=0.6,
                    label=f"{nombres[alg]}, {teoria}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Tiempo (s, escala log)")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
    fig.suptitle(f"Tiempo del algoritmo contra la cota teórica · {fuente} · mediana de al menos 3 corridas",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(ruta)
    print(f"gráfica guardada en {ruta.relative_to(AQUI.parent)}")


if __name__ == "__main__":
    main()
