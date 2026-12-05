"""Evaluación del CVRP (propuesta, 3.2 y sección 6).

Para el CVRP no hay un óptimo exacto a estos tamaños ni un resolvedor fuerte instalado, así que la referencia de cada
instancia es la MEJOR SOLUCIÓN CONOCIDA: el menor recorrido que encontró cualquiera de los métodos evaluados. Es una
cota superior del óptimo, por lo que los gaps medidos son cotas inferiores de los gaps verdaderos. La calidad de las
líneas base se comprueba contra el óptimo exacto en instancias de 7 clientes (tests/test_cvrp.py).

    python -m atencion.evaluar_cvrp           # n = 20, 50 y 100 con las cuatro distribuciones
    python -m atencion.evaluar_cvrp --rapido  # prueba chica
    python -m atencion.evaluar_cvrp --ortools # agrega OR-Tools, menos instancias (cvrp_ortools.json); entra a la referencia
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from . import base_cvrp as bc
from . import datos, estadistica
from .entrenar import cargar, dispositivo, instancias
from .evaluar import DISTRIBUCIONES, KS, RESULTADOS, _tiempo

TAMANOS = {20: 500, 50: 200, 100: 100}                  # instancias por celda
REINICIOS = {20: 10, 50: 10, 100: 5}                    # reinicios de ahorros con ruido de la mejor línea base
SEMILLA_BASE = 5000
TAMANOS_ORTOOLS = {20: 100, 50: 100, 100: 50}           # con OR-Tools cada instancia cuesta segundos de CPU
LIMITE_ORTOOLS = {20: 2.0, 50: 5.0, 100: 10.0}          # segundos por instancia (búsqueda local guiada)
PARES_ORTOOLS = (("OR-Tools", "Ahorros + búsqueda local con reinicios"), ("Modelo (mejor de 128) + búsqueda local", "OR-Tools"))
PARES = (("Modelo (mejor de 128)", "Ahorros + búsqueda local"), ("Modelo (mejor de 128) + búsqueda local", "Ahorros + búsqueda local"),
         ("Modelo (mejor de 128) + búsqueda local", "Ahorros + búsqueda local con reinicios"))


def semilla(distribucion, n):
    return SEMILLA_BASE + 31 * n + DISTRIBUCIONES.index(distribucion)


def _cpu(args):
    """Todos los métodos de CPU sobre una instancia: {nombre: (costo, segundos)}."""
    D, dem, rutas_modelo, reinicios, sem = args
    salida = {}
    t = time.perf_counter()
    salida["Vecino más cercano"] = (bc.costo(D, bc.vecino_mas_cercano_cvrp(D, dem)), time.perf_counter() - t)
    t = time.perf_counter()
    inicial = bc.ahorros(D, dem)
    t_ahorros = time.perf_counter() - t
    salida["Ahorros"] = (bc.costo(D, inicial), t_ahorros)
    t = time.perf_counter()
    mejorada = bc.busqueda_local(D, dem, inicial)
    salida["Ahorros + búsqueda local"] = (bc.costo(D, mejorada), t_ahorros + time.perf_counter() - t)
    t = time.perf_counter()
    c, _ = bc.mejor_conocida_cvrp(D, dem, reinicios=reinicios, semilla=sem)
    salida["Ahorros + búsqueda local con reinicios"] = (c, time.perf_counter() - t)
    for nombre, rutas in rutas_modelo.items():
        t = time.perf_counter()
        salida[nombre + " + búsqueda local"] = (bc.costo(D, bc.busqueda_local(D, dem, rutas)), time.perf_counter() - t)
    return salida


@torch.no_grad()
def _modelo(modelo, p, dem, dev):
    """{nombre: (largos [B], segundos)} y las rutas del mejor de 128, partidas por instancia."""
    B, N, _ = p.shape
    n = N - 1
    lote = lambda K: max(1, min(B, int(6e6 // (K * N))))
    salida, rutas128 = {}, None
    r, t = _tiempo(lambda: [modelo(p[i:i + lote(1)], dem[i:i + lote(1)], K=1, muestrear=False)[1][:, 0]
                            for i in range(0, B, lote(1))], dev)
    salida["Modelo (greedy)"] = (torch.cat(r), t)
    for K in KS:
        g = torch.Generator(device=dev).manual_seed(0)

        def mejor_de_k(i, K=K, g=g):
            ruta, largo, _ = modelo(p[i:i + lote(K)], dem[i:i + lote(K)], K=K, muestrear=True, g=g)
            m = largo.argmin(1)
            ar = torch.arange(len(m), device=dev)
            return largo[ar, m], ruta[ar, m]
        r, t = _tiempo(lambda: [mejor_de_k(i) for i in range(0, B, lote(K))], dev)
        salida[f"Modelo (mejor de {K})"] = (torch.cat([x[0] for x in r]), t)
        if K == KS[-1]:
            todas = torch.cat([torch.nn.functional.pad(x[1], (0, 2 * N + 1 - x[1].shape[1])) for x in r]).cpu().numpy()
            rutas128 = [bc.rutas_del_modelo(fila, n) for fila in todas]
    return salida, rutas128


def celda(modelo, dist, n, cantidad, dev, trabajadores, con_ortools=False):
    p, dem = instancias("cvrp", dist, n, cantidad, semilla(dist, n), dev)
    modelo_largos, rutas128 = _modelo(modelo, p, dem, dev)
    D = datos.distancias(p).cpu().numpy().astype(np.float64)
    dem_np = dem.cpu().numpy().astype(np.float64)
    # el largo que reporta el modelo debe coincidir con el recorrido de las rutas que armó
    largos128 = modelo_largos[f"Modelo (mejor de {KS[-1]})"][0].cpu().numpy()
    revisado = np.array([bc.costo(D[b], rutas128[b]) for b in range(cantidad)])
    assert np.abs(revisado - largos128).max() < 1e-3, "el largo del modelo no coincide con sus rutas"
    for b in range(cantidad):
        assert sorted(c for r in rutas128[b] for c in r) == list(range(1, n + 1)), "ruta del modelo incompleta"
        assert all(dem_np[b][r].sum() <= 1 + 1e-4 for r in rutas128[b]), "ruta del modelo pasada de capacidad"
    trabajos = [(D[b], dem_np[b], {f"Modelo (mejor de {KS[-1]})": rutas128[b]}, REINICIOS[n], b) for b in range(cantidad)]
    with ProcessPoolExecutor(trabajadores) as ex:
        cpu = list(ex.map(_cpu, trabajos, chunksize=max(1, cantidad // (4 * trabajadores))))
    costos, ms = {}, {}
    for nombre in cpu[0]:
        costos[nombre] = np.array([x[nombre][0] for x in cpu])
        ms[nombre] = float(np.mean([x[nombre][1] for x in cpu]) * 1000)
    for nombre, (largos, seg) in modelo_largos.items():
        costos[nombre] = largos.cpu().numpy().astype(np.float64)
        ms[nombre] = seg / cantidad * 1000
    if con_ortools:                                    # entra a la referencia: es la menor de TODAS las soluciones
        from .ortools_base import ortools_cvrp
        costos["OR-Tools"], seg = ortools_cvrp(D, dem_np, int(datos.capacidad(n)), LIMITE_ORTOOLS[n], trabajadores)
        ms["OR-Tools"] = seg / cantidad * 1000
    nombre_ls = f"Modelo (mejor de {KS[-1]}) + búsqueda local"
    ms[nombre_ls] += ms[f"Modelo (mejor de {KS[-1]})"]
    referencia = np.min(np.stack(list(costos.values())), 0)
    filas, gaps = {}, {}
    for nombre, c in costos.items():
        gaps[nombre] = (c - referencia) / referencia * 100
        filas[nombre] = {**estadistica.resumen(gaps[nombre]), "ms_por_instancia": ms[nombre]}
    quien = {nombre: float((costos[nombre] <= referencia + 1e-9).mean() * 100) for nombre in costos}
    return {"distribucion": dist, "n": n, "instancias": cantidad, "referencia": "mejor conocida entre los métodos",
            "capacidad": datos.capacidad(n), "reinicios": REINICIOS[n], "largo_referencia_medio": float(referencia.mean()),
            "ponen_la_referencia_pct": quien, "metodos": filas}, gaps


def evaluar(modelo, tamanos=TAMANOS, distribuciones=DISTRIBUCIONES, trabajadores=14, con_ortools=False, avisar=print):
    dev = next(modelo.parameters()).device
    pw, dw = instancias("cvrp", "uniforme", 20, 16, 1, dev)
    _modelo(modelo, pw, dw, dev)                       # calentamiento de CUDA
    celdas, comparaciones, crudos = [], [], {}
    for n, cantidad in tamanos.items():
        for dist in distribuciones:
            t = time.time()
            c, gaps = celda(modelo, dist, n, cantidad, dev, trabajadores, con_ortools)
            celdas.append(c)
            crudos.update({f"{dist}|{n}|{k}": v.astype("float32") for k, v in gaps.items()})
            for mod, otro in PARES + (PARES_ORTOOLS if con_ortools else ()):
                comparaciones.append({"distribucion": dist, "n": n, "a": mod, "b": otro,
                                      **estadistica.diferencia_pareada(gaps[mod], gaps[otro])})
            avisar(f"n={n} {dist} ({time.time() - t:.0f} s): " +
                   ", ".join(f"{k} {v['media']:.2f} %" for k, v in c["metodos"].items()))
    return {"celdas": celdas, "comparaciones_pareadas": comparaciones}, crudos


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--rapido", action="store_true")
    a.add_argument("--trabajadores", type=int, default=14)
    a.add_argument("--ortools", action="store_true", help="agrega OR-Tools; menos instancias por celda; guarda en cvrp_ortools.json")
    a.add_argument("--modelo", default=None)
    args = a.parse_args()
    dev = dispositivo()
    modelo = cargar("cvrp", dev, args.modelo)
    tamanos = {20: 40, 50: 20} if args.rapido else (TAMANOS_ORTOOLS if args.ortools else TAMANOS)
    resultado, crudos = evaluar(modelo, tamanos, trabajadores=args.trabajadores, con_ortools=args.ortools)
    RESULTADOS.mkdir(exist_ok=True)
    nombre = "cvrp" + ("_ortools" if args.ortools else "") + ("_rapido" if args.rapido else "")
    np.savez_compressed(RESULTADOS / f"{nombre}_gaps.npz", **crudos)
    (RESULTADOS / f"{nombre}.json").write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
