"""Evaluación del TSP sin sesgo (propuesta, sección 6).

Para cada tamaño n y cada distribución de puntos se generan instancias con semilla fija (distintas de las de
entrenamiento y validación), se calcula UNA referencia por instancia (exacta si n <= 20, mejor ILS si no) y todos
los métodos se miden contra ella: gap = (L - L_ref) / L_ref. Se reporta la distribución completa del gap.

    python -m atencion.evaluar tsp           # todas las celdas de n × distribución
    python -m atencion.evaluar tsp --rapido  # solo n = 20 y 50, para probar
    python -m atencion.evaluar tsp --ortools # lo mismo con OR-Tools y menos instancias (tsp_ortools.json)
    python -m atencion.evaluar referencia    # qué tan buena es la referencia ILS (no necesita el modelo)
"""
import argparse
import json
import time

import numpy as np
import torch

from . import base, datos, estadistica
from .entrenar import cargar, dispositivo
from .referencia import ITERACIONES_ILS, mejor_conocida

RESULTADOS = datos.RAIZ / "resultados"
TAMANOS = {10: 1000, 20: 1000, 50: 500, 100: 300, 200: 200}         # instancias por celda
DISTRIBUCIONES = ("uniforme", "agrupada", "variable", "ciudad")
KS = (16, 128)
# diferencias pareadas que se reportan: (modelo, línea base) sobre las mismas instancias
PARES = (("Modelo (greedy)", "2-opt"), ("Modelo (mejor de 16)", "2-opt + Or-opt"), ("Modelo (mejor de 128)", "2-opt + Or-opt"),
         ("Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt"))
SEMILLA_BASE = 1000
# Comparación con OR-Tools (propuesta, 3.1): menos instancias por celda porque cada una cuesta segundos de CPU, y un
# límite de tiempo por instancia que crece con n (búsqueda local guiada, ver ortools_base.py)
TAMANOS_ORTOOLS = {10: 100, 20: 100, 50: 100, 100: 100, 200: 50}
LIMITE_ORTOOLS = {10: 0.5, 20: 1.0, 50: 2.0, 100: 4.0, 200: 8.0}        # segundos por instancia
PARES_ORTOOLS = (("Modelo (mejor de 128) + 2-opt + Or-opt", "OR-Tools"), ("OR-Tools", "2-opt + Or-opt"))


def semilla(distribucion, n):
    return SEMILLA_BASE + 31 * n + DISTRIBUCIONES.index(distribucion)


def _tiempo(f, dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    r = f()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return r, time.time() - t


@torch.no_grad()
def metodos(modelo, p, d, dev, con_ortools=False):
    """{nombre: (largo [B], segundos en total)} de cada método sobre las mismas instancias."""
    B, n, _ = p.shape
    lote_modelo = lambda K: max(1, min(B, int(6e6 // (K * n))))
    salida = {}

    nn_, t_nn = _tiempo(lambda: base.vecino_mas_cercano(d), dev)
    salida["Vecino más cercano"] = (base.longitud(d, nn_), t_nn)
    for nombre, f in (("2-opt", base.dos_opt), ("Or-opt", base.or_opt), ("2-opt + Or-opt", base.busqueda_local)):
        r, t = _tiempo(lambda: f(d, nn_), dev)
        salida[nombre] = (base.longitud(d, r), t + t_nn)

    def greedy(x):
        return modelo(x, K=1, muestrear=False)[0][:, 0]
    r, t = _tiempo(lambda: torch.cat([greedy(p[i:i + lote_modelo(1)]) for i in range(0, B, lote_modelo(1))]), dev)
    salida["Modelo (greedy)"] = (base.longitud(d, r), t)
    for K in KS:
        g = torch.Generator(device=dev).manual_seed(0)

        def mejor_de_k(x, K=K, g=g):
            ruta, largo, _ = modelo(x, K=K, muestrear=True, g=g)
            return ruta[torch.arange(len(x), device=dev), largo.argmin(1)]
        r, t = _tiempo(lambda: torch.cat([mejor_de_k(p[i:i + lote_modelo(K)]) for i in range(0, B, lote_modelo(K))]), dev)
        salida[f"Modelo (mejor de {K})"] = (base.longitud(d, r), t)
        if K == KS[-1]:
            r2, t2 = _tiempo(lambda: base.busqueda_local(d, r), dev)
            salida[f"Modelo (mejor de {K}) + 2-opt + Or-opt"] = (base.longitud(d, r2), t + t2)
    if con_ortools:
        from .ortools_base import ortools_tsp
        r, seg = ortools_tsp(d.cpu(), LIMITE_ORTOOLS[n])           # seg: suma de lo que tardó cada instancia
        salida["OR-Tools"] = (base.longitud(d, r.to(dev)), seg)
    return salida


def referencia(dist, n, cantidad, p, d, dev):
    archivo = RESULTADOS / "ref" / f"tsp_{dist}_n{n}_c{cantidad}_s{semilla(dist, n)}_v2.pt"
    if archivo.exists():
        return torch.load(archivo).to(dev)
    ref = mejor_conocida(d)
    archivo.parent.mkdir(exist_ok=True)
    torch.save(ref.cpu(), archivo)
    return ref


def celda(modelo, dist, n, cantidad, dev, con_ortools=False):
    p = datos.puntos(dist, n, cantidad, semilla(dist, n), dev)
    d = datos.distancias(p)
    ref, t_ref = _tiempo(lambda: referencia(dist, n, cantidad, p, d, dev), dev)
    filas = {}
    gaps = {}
    for nombre, (largo, seg) in metodos(modelo, p, d, dev, con_ortools).items():
        gap = (largo - ref) / ref * 100
        gaps[nombre] = gap
        filas[nombre] = {**estadistica.resumen(gap), "ms_por_instancia": seg / cantidad * 1000,
                         "gap_negativo": float((gap < -1e-4).float().mean() * 100)}
    return {"distribucion": dist, "n": n, "instancias": cantidad, "referencia": "exacta" if n <= 20 else "mejor ILS",
            "largo_referencia_medio": float(ref.mean()), "metodos": filas}, gaps


def evaluar(modelo, tamanos=TAMANOS, distribuciones=DISTRIBUCIONES, con_ortools=False, avisar=print):
    dev = next(modelo.parameters()).device
    celdas, comparaciones, crudos = [], [], {}
    for n in (20, 50):                         # calentamiento: la primera llamada a cada método paga la inicialización de CUDA
        pw = datos.puntos("uniforme", n, 16, 1, dev)
        metodos(modelo, pw, datos.distancias(pw), dev)
    for n, cantidad in tamanos.items():
        for dist in distribuciones:
            c, gaps = celda(modelo, dist, n, cantidad, dev, con_ortools)
            celdas.append(c)
            crudos.update({f"{dist}|{n}|{k}": v.cpu().numpy().astype("float32") for k, v in gaps.items()})
            for mod, otro in PARES + (PARES_ORTOOLS if con_ortools else ()):
                comparaciones.append({"distribucion": dist, "n": n, "a": mod, "b": otro,
                                      **estadistica.diferencia_pareada(gaps[mod], gaps[otro])})
            avisar(f"n={n} {dist}: " + ", ".join(f"{k} {v['media']:.2f} %" for k, v in c["metodos"].items()))
    return {"celdas": celdas, "comparaciones_pareadas": comparaciones}, crudos


@torch.no_grad()
def calidad_de_la_referencia(dev, avisar=print):
    """Qué tan buena es la referencia cuando no es exacta: ILS contra el óptimo exacto en n = 12 y 20, y ILS con
    presupuesto normal contra ILS con 5 veces más iteraciones en n = 50 y 100."""
    salida = []
    for n, cantidad in ((12, 300), (20, 300)):
        d = datos.distancias(datos.puntos("uniforme", n, cantidad, 777, dev))
        exacto = mejor_conocida(d)
        for iteraciones in (100, 300, 1000):
            largo = base.longitud(d, base.ils(d, iteraciones))
            gap = (largo - exacto) / exacto * 100
            salida.append({"n": n, "iteraciones": iteraciones, "contra": "óptimo exacto", "gap_medio": float(gap.mean()),
                           "en_el_optimo": float((gap < 1e-4).float().mean() * 100), "maximo": float(gap.max())})
            avisar(json.dumps(salida[-1]))
    for n, cantidad, veces in ((50, 200, 5), (100, 100, 5), (200, 50, 3)):
        d = datos.distancias(datos.puntos("uniforme", n, cantidad, 778, dev))
        its = ITERACIONES_ILS[n]
        normal = base.longitud(d, base.ils(d, its))
        largo = base.longitud(d, base.ils(d, veces * its, semilla=1))
        gap = (normal - largo) / largo * 100
        salida.append({"n": n, "iteraciones": its, "contra": f"ILS con {veces} veces más iteraciones",
                       "gap_medio": float(gap.mean()), "en_el_optimo": float((gap < 1e-4).float().mean() * 100),
                       "maximo": float(gap.max())})
        avisar(json.dumps(salida[-1]))
    return salida


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("que", choices=("tsp", "referencia"), help="tsp: evalúa el modelo; referencia: qué tan buena es la referencia ILS")
    a.add_argument("--rapido", action="store_true")
    a.add_argument("--ortools", action="store_true", help="agrega OR-Tools; menos instancias por celda; guarda en tsp_ortools.json")
    a.add_argument("--modelo", default=None)
    args = a.parse_args()
    dev = dispositivo()
    RESULTADOS.mkdir(exist_ok=True)
    if args.que == "referencia":
        (RESULTADOS / "referencia_calidad.json").write_text(
            json.dumps(calidad_de_la_referencia(dev), ensure_ascii=False, indent=1), encoding="utf-8")
    else:
        modelo = cargar("tsp", dev, args.modelo)
        tamanos = {20: 200, 50: 100} if args.rapido else (TAMANOS_ORTOOLS if args.ortools else TAMANOS)
        resultado, crudos = evaluar(modelo, tamanos, con_ortools=args.ortools)
        nombre = "tsp" + ("_ortools" if args.ortools else "") + ("_rapido" if args.rapido else "")
        np.savez_compressed(RESULTADOS / f"{nombre}_gaps.npz", **crudos)
        (RESULTADOS / f"{nombre}.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
