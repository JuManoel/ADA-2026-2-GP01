"""Escritura de trazas y resultados en entrega2/evidencias/metaheuristica/."""

import csv
import json
from pathlib import Path

EVIDENCIAS = Path(__file__).resolve().parents[1] / "evidencias" / "metaheuristica"


def tx(t):
    return "" if t is None else "(" + ", ".join(str(x) for x in t) + ")"


def guardar_traza_recocido(ruta, res):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["paso", "T", "actual", "p_actual", "vecino", "p_vecino", "delta", "prob_aceptar",
                    "acepta", "mejor", "p_mejor"])
        for p in res["traza"]:
            w.writerow([p["paso"], f"{p['T']:.6f}", tx(p["actual"]), p["p_actual"], tx(p["vecino"]),
                        "" if p["p_vecino"] is None else p["p_vecino"],
                        "" if p["delta"] is None else p["delta"], "" if p["prob"] is None else p["prob"],
                        "" if p["acepta"] is None else int(p["acepta"]), tx(p["mejor"]), p["p_mejor"]])


def guardar_traza_local(ruta, res):
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pasada", "ranura", "opciones_con_respuesta_real", "precisiones", "actual", "p_actual"])
        for p in res["traza"]:
            w.writerow([p["pasada"], p["ranura"], " ".join(map(str, p.get("opciones_reales", []))),
                        " ".join(f"{o}:{v}" for o, v in p.get("precisiones", {}).items()),
                        tx(p["actual"]), p["p_actual"]])


def resumen(res):
    return {k: (list(v) if isinstance(v, tuple) else v) for k, v in res.items() if k != "traza"}


def guardar_json(ruta, datos):
    json.dump(datos, open(ruta, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
