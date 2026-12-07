"""Script de control: ejecuta reparto uniforme, UCB1 o eliminación sucesiva con semilla fija.

Ejemplos, desde la raíz del repositorio:

    python entrega2/control.py --algoritmo uniforme --B 1500 --semilla 1
    python entrega2/control.py --algoritmo ucb1 --B 1500 --semilla 1
    python entrega2/control.py --algoritmo ucb1 --B 1500 --semilla 0 --repeticiones 100 --sin-traza
    python entrega2/control.py --algoritmo eliminacion --B 1500 --semilla 1
    python entrega2/control.py --algoritmo eliminacion --B 1500 --semilla 1 --escala 0.25

Usa el oráculo de caché real: respuestas de Qwen3-1.7B ya generadas, con las
instancias de búsqueda del curso (o las propias con --datos propios).

Imprime y guarda en entrega2/evidencias/:
  - control_<algoritmo>_<oraculo>_B<B>_s<semilla>_r<repeticiones>.json: resultado
    de cada repetición (configuración ganadora, precisión en búsqueda, consultas,
    tiempo) y el resumen;
  - traza_<algoritmo>_<oraculo>_B<B>_s<semilla>.csv: traza paso a paso de la
    primera repetición (una fila por consulta).

La repetición r usa la semilla  semilla + r.

La eliminación sucesiva acepta --delta (confianza 1 − delta, por defecto 0.05) y
--escala (multiplica el radio de confianza; 1 es la versión con garantía y un valor
menor es la variante práctica, que elimina antes pero pierde la garantía). Con
--escala distinto de 1 el nombre de los archivos lleva el sufijo _c<escala>.
"""

import argparse
import csv
import functools
import json
import statistics
import sys
import time
from pathlib import Path

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI))

from bandidos.espacio import RANURAS  # noqa: E402
from bandidos.oraculos import crear  # noqa: E402
from bandidos.eliminacion_sucesiva import eliminacion_sucesiva  # noqa: E402
from bandidos.reparto_uniforme import reparto_uniforme  # noqa: E402
from bandidos.ucb1 import ucb1  # noqa: E402

ALGORITMOS = {"uniforme": reparto_uniforme, "ucb1": ucb1, "eliminacion": eliminacion_sucesiva}
# Nombre de la última columna de la traza: lo que cada algoritmo anota en cada consulta.
COLUMNA_EXTRA = {"uniforme": "indice_ucb", "ucb1": "indice_ucb", "eliminacion": "ronda"}
EVIDENCIAS = AQUI / "evidencias"


def tupla_texto(config):
    return "(" + ", ".join(str(config[r]) for r in RANURAS) + ")"


def guardar_traza(ruta, res, oraculo, columna_extra="indice_ucb"):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paso", "brazo", "configuracion", "instancia", "recompensa", columna_extra])
        for paso, brazo, inst, r, extra in res.traza:
            w.writerow([paso, brazo, tupla_texto(oraculo.config(brazo)), inst, r,
                        "" if extra is None else extra])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--algoritmo", choices=ALGORITMOS, required=True)
    ap.add_argument("--B", type=int, required=True, help="presupuesto de consultas (configuración, instancia)")
    ap.add_argument("--semilla", type=int, default=1)
    ap.add_argument("--datos", choices=["curso", "propios"], default="curso",
                    help="instancias de búsqueda del oráculo de caché")
    ap.add_argument("--repeticiones", type=int, default=1)
    ap.add_argument("--sin-traza", action="store_true", help="no guardar la traza paso a paso")
    ap.add_argument("--delta", type=float, default=0.05,
                    help="eliminación sucesiva: la confianza es 1 − delta")
    ap.add_argument("--escala", type=float, default=1.0,
                    help="eliminación sucesiva: factor del radio de confianza (1 = con garantía)")
    a = ap.parse_args(argv)
    if a.B < 1:
        ap.error("B debe ser al menos 1")
    if a.algoritmo != "eliminacion" and (a.delta != 0.05 or a.escala != 1.0):
        ap.error("--delta y --escala solo valen para --algoritmo eliminacion")
    if not 0 < a.delta < 1 or a.escala <= 0:
        ap.error("delta debe estar en (0, 1) y escala debe ser positiva")

    oraculo = crear(a.datos)
    carpeta, etiqueta = EVIDENCIAS, f"cache_{a.datos}"
    prec = oraculo.precisiones()
    mejor = oraculo.mejor()
    algoritmo = ALGORITMOS[a.algoritmo]
    nombre = a.algoritmo
    if a.algoritmo == "eliminacion":
        algoritmo = functools.partial(eliminacion_sucesiva, delta=a.delta, escala=a.escala)
        if a.escala != 1.0:
            nombre += f"_c{a.escala:g}"
    carpeta.mkdir(parents=True, exist_ok=True)
    print(f"oráculo de caché real: {', '.join(oraculo.rutas_cache)} · "
          f"{oraculo.n_instancias} instancias de búsqueda ({a.datos})")
    print(f"{nombre} · oráculo {etiqueta} · K = {oraculo.K} brazos · B = {a.B} "
          f"(m = {a.B / oraculo.K:.3g} por brazo) · semilla {a.semilla} · {a.repeticiones} repetición(es)")
    print(f"mejor configuración real: {tupla_texto(oraculo.config(mejor))} con {prec[mejor]:.0%}")

    filas = []
    t0 = time.perf_counter()
    for r in range(a.repeticiones):
        semilla = a.semilla + r
        res = algoritmo(oraculo, a.B, semilla, guardar_traza=(r == 0 and not a.sin_traza))
        cfg = oraculo.config(res.elegido)
        filas.append({
            "repeticion": r, "semilla": semilla, "brazo": res.elegido,
            "config": cfg, "precision_busqueda": prec[res.elegido],
            "media_empirica": res.media_empirica, "tiradas_elegido": res.tiradas_elegido,
            "acierta_mejor": res.elegido == mejor,
            "arrepentimiento": prec[mejor] - prec[res.elegido],
            "consultas": res.consultas, "brazos_tirados": res.brazos_tirados,
            "segundos": round(res.segundos, 4),
        })
        if r == 0:
            print(f"\nrepetición 0 (semilla {semilla}):")
            print(f"  configuración ganadora  {tupla_texto(cfg)}, temperatura {cfg['temperatura']}")
            print(f"  precisión en búsqueda   {prec[res.elegido]:.0%} (real, sobre las {oraculo.n_instancias} instancias)")
            print(f"  media empírica          {res.media_empirica:.3f} en {res.tiradas_elegido} tirada(s)")
            print(f"  consultas consumidas    {res.consultas} de B = {a.B}")
            print(f"  tiempo                  {res.segundos:.3f} s")
            if a.algoritmo == "eliminacion":
                e = res.extra
                print(f"  rondas                  {e['rondas']} · brazos activos al final {e['activos_final']} de {res.K}"
                      f" · confianza 1 − δ = {1 - e['delta']:.2f}, escala del radio {e['escala']:g}")
                for ronda, r, caidos in e["eliminaciones"]:
                    print(f"  ronda {ronda:>4}: radio {r:.3f}, se eliminan {len(caidos)} brazo(s)")
                if not e["eliminaciones"]:
                    print("  no se eliminó ningún brazo")
            if res.traza is not None:
                ruta = carpeta / f"traza_{nombre}_{etiqueta}_B{a.B}_s{semilla}.csv"
                guardar_traza(ruta, res, oraculo, COLUMNA_EXTRA[a.algoritmo])
                print(f"  traza                   {ruta.relative_to(AQUI.parent)} ({len(res.traza)} filas)")

    precs = [f["precision_busqueda"] for f in filas]
    resumen = {
        "algoritmo": nombre, "oraculo": etiqueta,
        "fuente": oraculo.rutas_cache, "K": oraculo.K, "B": a.B,
        "m": a.B / oraculo.K, "semilla_inicial": a.semilla, "repeticiones": a.repeticiones,
        "mejor_real": {"brazo": mejor, "config": oraculo.config(mejor), "precision": prec[mejor]},
        "precision_media": statistics.mean(precs),
        "precision_desviacion": statistics.stdev(precs) if len(precs) > 1 else 0.0,
        "tasa_acierto": sum(f["acierta_mejor"] for f in filas) / len(filas),
        "consultas_max": max(f["consultas"] for f in filas),
        "consultas_media": statistics.mean(f["consultas"] for f in filas),
        "segundos_total": round(time.perf_counter() - t0, 3),
    }
    ruta = carpeta / f"control_{nombre}_{etiqueta}_B{a.B}_s{a.semilla}_r{a.repeticiones}.json"
    json.dump({"resumen": resumen, "repeticiones": filas}, open(ruta, "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    if a.repeticiones > 1:
        print(f"\n{a.repeticiones} repeticiones: precisión en búsqueda {resumen['precision_media']:.1%} "
              f"± {resumen['precision_desviacion']:.1%}, aciertan la mejor {resumen['tasa_acierto']:.0%}, "
              f"{resumen['segundos_total']:.1f} s en total")
    print(f"resultado guardado en {ruta.relative_to(AQUI.parent)}")


if __name__ == "__main__":
    main()
