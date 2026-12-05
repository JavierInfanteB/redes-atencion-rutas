"""Evaluación con instancias reales de TSPLIB (propuesta, 3.1: «instancias estándar con óptimo conocido»).

Las 19 instancias de `datos/tsplib/` (51 a 200 ciudades) tienen óptimo publicado, así que aquí el gap se mide contra
el ÓPTIMO VERDADERO y no contra una referencia heurística. Todas son más grandes que lo que vio el modelo al entrenar
(n <= 50), de modo que esta evaluación mide, además, cuánto se degrada fuera de tamaño.

Todos los métodos se miden con la métrica de TSPLIB (EUC_2D: distancia euclidiana redondeada al entero más cercano);
el modelo recibe las coordenadas escaladas al cuadrado unitario sin deformarlas, como en la distribución «ciudad».

    python -m atencion.evaluar_tsplib            # guarda resultados/tsplib.json
    python -m atencion.evaluar_tsplib --rapido   # solo las tres primeras instancias, para probar
"""
import argparse
import gzip
import json

import numpy as np
import torch

from . import base, datos, estadistica
from .entrenar import cargar, dispositivo
from .evaluar import KS, RESULTADOS, _tiempo
from .referencia import ITERACIONES_ILS

TSPLIB = datos.RAIZ / "datos" / "tsplib"
LIMITES_ORTOOLS = (1.0, 10.0)               # segundos por instancia
ILS_CORRIDAS = 32                           # corridas independientes de la ILS por instancia (mismo presupuesto que la referencia)
PARES = (("Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt"), ("OR-Tools (10 s)", "Modelo (mejor de 128) + 2-opt + Or-opt"),
         ("ILS (una corrida)", "OR-Tools (10 s)"))


def optimos():
    return json.loads((TSPLIB / "optimos.json").read_text(encoding="utf-8"))["optimos"]


def leer(nombre):
    """Coordenadas [n, 2] (float64) de una instancia EUC_2D de TSPLIB."""
    with gzip.open(TSPLIB / f"{nombre}.tsp.gz", "rt", encoding="latin-1") as f:
        lineas = [x.strip() for x in f]
    cabecera = {k.strip(): v.strip() for k, v in (x.split(":", 1) for x in lineas if ":" in x)}
    assert cabecera["EDGE_WEIGHT_TYPE"] == "EUC_2D", f"{nombre}: solo se leen instancias EUC_2D"
    inicio = lineas.index("NODE_COORD_SECTION") + 1
    filas = []
    for x in lineas[inicio:]:
        if x == "EOF":
            break
        filas.append([float(v) for v in x.split()[1:3]])
    xy = np.array(filas)
    assert len(xy) == int(cabecera["DIMENSION"]), f"{nombre}: faltan ciudades"
    return xy


def distancias_tsplib(xy):
    """Matriz [1, n, n] con la regla de TSPLIB: euclidiana redondeada al entero más cercano (exacta en float32 aquí)."""
    d = np.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return torch.from_numpy(np.floor(d + 0.5)).float()[None]


def unitario(xy):
    """Escala al cuadrado unitario sin deformar (como la distribución «ciudad»): lo que recibe el modelo."""
    return torch.from_numpy((xy - xy.min(0)) / (xy.max(0) - xy.min(0)).max()).float()[None]


@torch.no_grad()
def instancia(modelo, nombre, optimo, dev, avisar=print):
    xy = leer(nombre)
    n = len(xy)
    d = distancias_tsplib(xy).to(dev)
    p = unitario(xy).to(dev)
    largo = lambda r: float(base.longitud(d, r.view(1, n))[0])
    salida = {}

    nn, t_nn = _tiempo(lambda: base.vecino_mas_cercano(d), dev)
    salida["Vecino más cercano"] = (largo(nn), t_nn)
    r, t = _tiempo(lambda: base.busqueda_local(d, nn), dev)
    salida["2-opt + Or-opt"] = (largo(r), t + t_nn)
    r, t = _tiempo(lambda: modelo(p, K=1, muestrear=False)[0][:, 0], dev)
    salida["Modelo (greedy)"] = (largo(r), t)
    K = KS[-1]
    g = torch.Generator(device=dev).manual_seed(0)

    def mejor_de_k():
        ruta, l, _ = modelo(p, K=K, muestrear=True, g=g)
        return ruta[0, l[0].argmin()]
    r, t = _tiempo(mejor_de_k, dev)
    salida[f"Modelo (mejor de {K})"] = (largo(r), t)
    r2, t2 = _tiempo(lambda: base.busqueda_local(d, r.view(1, n)), dev)
    salida[f"Modelo (mejor de {K}) + 2-opt + Or-opt"] = (largo(r2), t + t2)

    # ILS con el mismo presupuesto que la referencia de la evaluación sintética, en ILS_CORRIDAS corridas independientes:
    # dice qué tan lejos del óptimo verdadero queda UNA corrida (lo que se usó como referencia) y la mejor de todas.
    iteraciones = ITERACIONES_ILS[100 if n <= 100 else 200]
    copias = d.expand(ILS_CORRIDAS, n, n).contiguous()
    r, t = _tiempo(lambda: base.ils(copias, iteraciones, semilla=1), dev)
    l_ils = base.longitud(copias, r).cpu().numpy()
    salida["ILS (una corrida)"] = (float(l_ils.mean()), t / ILS_CORRIDAS)
    salida[f"ILS (mejor de {ILS_CORRIDAS})"] = (float(l_ils.min()), t)

    from .ortools_base import ortools_tsp
    for limite in LIMITES_ORTOOLS:
        r, seg = ortools_tsp(d.cpu(), limite, escala=1)
        salida[f"OR-Tools ({limite:g} s)"] = (largo(r[0].to(dev)), seg)
    gap = lambda l: (l - optimo) / optimo * 100
    avisar(f"{nombre} (n={n}, óptimo {optimo}): " + ", ".join(f"{k} {gap(v[0]):.2f} %" for k, v in salida.items()))
    return {"nombre": nombre, "n": n, "optimo": optimo,
            "metodos": {k: {"largo": v[0], "gap": gap(v[0]), "segundos": v[1]} for k, v in salida.items()},
            "ils_gaps_corridas": [float(gap(x)) for x in l_ils]}


def evaluar(modelo, nombres=None, avisar=print):
    dev = next(modelo.parameters()).device
    opt = optimos()
    nombres = nombres or sorted(opt, key=lambda k: (len(leer(k)), k))
    pw = datos.puntos("uniforme", 20, 16, 1, dev)                 # calentamiento de CUDA
    modelo(pw, K=1, muestrear=False)
    filas = [instancia(modelo, nombre, opt[nombre], dev, avisar) for nombre in nombres]
    gaps = {m: np.array([f["metodos"][m]["gap"] for f in filas]) for m in filas[0]["metodos"]}
    resumen = {m: {**estadistica.resumen(g), "segundos_medios": float(np.mean([f["metodos"][m]["segundos"] for f in filas]))}
               for m, g in gaps.items()}
    pareadas = [{"a": a, "b": b, **estadistica.diferencia_pareada(gaps[a], gaps[b])} for a, b in PARES]
    return {"fuente": "TSPLIB (Reinelt, 1991), métrica EUC_2D redondeada", "instancias": filas, "resumen": resumen,
            "comparaciones_pareadas": pareadas}, {m: g.astype("float32") for m, g in gaps.items()}


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--rapido", action="store_true")
    a.add_argument("--modelo", default=None)
    args = a.parse_args()
    dev = dispositivo()
    modelo = cargar("tsp", dev, args.modelo)
    nombres = ["eil51", "berlin52", "st70"] if args.rapido else None
    resultado, crudos = evaluar(modelo, nombres)
    RESULTADOS.mkdir(exist_ok=True)
    nombre = "tsplib_rapido" if args.rapido else "tsplib"
    np.savez_compressed(RESULTADOS / f"{nombre}_gaps.npz", **crudos)
    (RESULTADOS / f"{nombre}.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
