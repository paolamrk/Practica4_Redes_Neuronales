# -*- coding: utf-8 -*-
"""Resumen de la Parte 3 (experimento controlado) — compartido por el equipo.

No modifica cnn_lab_scaffold.py: solo lee los JSON que escribe `--part ablation`.

Convención del equipo para las dos semillas de cada familia:
    semilla 42 →  python cnn_lab_scaffold.py --part ablation --ablation <familia> --epochs 4 --seed 42
                  (guarda en outputs/03_ablacion_<familia>.json)
    semilla 7  →  python cnn_lab_scaffold.py --part ablation --ablation <familia> --epochs 4 --seed 7 --out outputs/seed7
                  (guarda en outputs/seed7/03_ablacion_<familia>.json)

Regla para elegir la ganadora de una familia (solo VALIDACIÓN):
    1. Se toma la variante con mayor exactitud de validación MEDIA entre semillas.
    2. Si no es la variante base, solo se acepta el cambio si hay evidencia: la diferencia
       contra la base supera la variación entre semillas de ambas Y gana con cada semilla.
    3. Sin evidencia ("empate") se queda la variante base, que es la más simple/barata.
"""
import ast
import json
from pathlib import Path

import numpy as np

SEMILLAS = {42: "", 7: "seed7"}          # semilla → subcarpeta dentro de outputs/

# Variante base de cada familia = valores por defecto de SimpleCNN
BASE = {
    "width": "c1=16, c2=32",
    "kernel": "k=3",
    "bn": "use_bn=False",
    "dropout": "p_drop=0.0",
    "augment": "augment=False",
}
DUENO = {"width": "Dafne", "kernel": "Dafne", "augment": "Paola", "dropout": "Paola", "bn": "Jorge"}


def comando(familia, semilla):
    extra = "" if not SEMILLAS[semilla] else f" --out outputs/{SEMILLAS[semilla]}"
    return f"python cnn_lab_scaffold.py --part ablation --ablation {familia} --epochs 4 --seed {semilla}{extra}"


def config(variante: str):
    """'c1=8, c2=16' → ({'c1': 8, 'c2': 16}, augment=False)."""
    cfg = {}
    for parte in variante.split(", "):
        k, v = parte.split("=")
        cfg[k] = ast.literal_eval(v)
    augment = bool(cfg.pop("augment", False))
    return cfg, augment


def disponible(familia, out="outputs"):
    return all((Path(out) / sub / f"03_ablacion_{familia}.json").exists() for sub in SEMILLAS.values())


def cargar(familia, out="outputs"):
    res = {}
    for semilla, sub in SEMILLAS.items():
        p = Path(out) / sub / f"03_ablacion_{familia}.json"
        if not p.exists():
            raise FileNotFoundError(f"Falta {p}. Ejecuta: {comando(familia, semilla)}")
        res[semilla] = {r["config"]: r for r in json.loads(p.read_text(encoding="utf-8"))}
    return res


def resumen(familia, out="outputs"):
    res = cargar(familia, out)
    variantes = list(res[42])
    stats = {}
    for v in variantes:
        filas = [res[s][v] for s in SEMILLAS]
        acc = np.array([r["val_acc"] for r in filas])
        stats[v] = dict(media=float(acc.mean()), rango=float(acc.max() - acc.min()),
                        brecha=float(np.mean([r["gap"] for r in filas])),
                        train=float(np.mean([r["train_acc"] for r in filas])),
                        s_epoca=float(np.mean([r["s_per_epoch"] for r in filas])),
                        params=filas[0]["params"])
    base = BASE[familia]
    mejor = max(stats, key=lambda v: stats[v]["media"])
    if mejor == base:
        otras = [v for v in stats if v != base]
        rival = max(otras, key=lambda v: stats[v]["media"])
        evidencia = None                    # la base gana: no se cambia nada
        ganadora = base
    else:
        rival = base
        dif = stats[mejor]["media"] - stats[base]["media"]
        ruido = max(stats[mejor]["rango"], stats[base]["rango"])
        gana_siempre = all(res[s][mejor]["val_acc"] > res[s][base]["val_acc"] for s in SEMILLAS)
        evidencia = bool(dif > ruido and gana_siempre)
        ganadora = mejor if evidencia else base
    dif = stats[mejor]["media"] - stats[rival]["media"]
    ruido = max(stats[mejor]["rango"], stats[rival]["rango"])
    cfg, aug = config(ganadora)
    if ganadora == base:
        veredicto = ("la base gana" if mejor == base else
                     f"empate: '{mejor}' no supera el ruido → se queda la base")
    else:
        veredicto = "el cambio gana con evidencia"
    return dict(familia=familia, res=res, stats=stats, base=base, mejor=mejor, rival=rival,
                dif=dif, ruido=ruido, evidencia=evidencia, ganadora=ganadora,
                cfg=cfg, augment=aug, veredicto=veredicto)


def tabla_md(r):
    """Tabla por variante y semilla + medias (para el notebook y el reporte)."""
    filas = ["| Variante | Semilla | Parámetros | Val acc | Train acc | Brecha (train−val) | s/época |",
             "|---|---|---|---|---|---|---|"]
    for s in SEMILLAS:
        for v, x in r["res"][s].items():
            filas.append(f"| {v} | {s} | {x['params']:,} | {x['val_acc']:.4f} | {x['train_acc']:.4f} "
                         f"| {x['gap']:+.4f} | {x['s_per_epoch']:.1f} |")
    for v, x in r["stats"].items():
        marca = " ← ganadora" if v == r["ganadora"] else ""
        filas.append(f"| **{v}**{marca} | media | {x['params']:,} | **{x['media']:.4f}** | {x['train']:.4f} "
                     f"| {x['brecha']:+.4f} | {x['s_epoca']:.1f} |")
    return "\n".join(filas)


def texto_veredicto(r):
    return (f"Mejor media: **{r['mejor']}** ({r['stats'][r['mejor']]['media']:.4f}). "
            f"Diferencia contra {r['rival']}: {100 * r['dif']:+.2f} pts; variación entre semillas: "
            f"{100 * r['ruido']:.2f} pts. → **{r['veredicto']}**. Ganadora: `{r['ganadora']}`.")


def tabla_ganadoras(familias=tuple(BASE), out="outputs"):
    filas = ["| Familia | Responsable | Ganadora (validación) | Val acc media | vs. base | Veredicto |",
             "|---|---|---|---|---|---|"]
    listas, faltan = {}, []
    for f in familias:
        if not disponible(f, out):
            faltan.append(f)
            filas.append(f"| {f} | {DUENO[f]} | *pendiente* | — | — | falta correr |")
            continue
        r = resumen(f, out)
        listas[f] = r
        vs = r["stats"][r["ganadora"]]["media"] - r["stats"][r["base"]]["media"]
        filas.append(f"| {f} | {DUENO[f]} | `{r['ganadora']}` | {r['stats'][r['ganadora']]['media']:.4f} "
                     f"| {100 * vs:+.2f} pts | {r['veredicto']} |")
    return "\n".join(filas), listas, faltan
