"""OR-Tools (Perron y Furnon, Google) como línea base externa para el TSP y el CVRP.

Se usa su módulo de rutas con el primer recorrido de «arco más barato» y la metaheurística de búsqueda local guiada
(GUIDED_LOCAL_SEARCH) con un límite de tiempo por instancia. Las distancias se pasan como enteros (OR-Tools solo
trabaja con enteros): las de TSPLIB ya lo son (escala 1) y las demás se multiplican por un millón; el largo que se
reporta se vuelve a calcular con la matriz original, así que todos los métodos se miden con la misma regla.

Cada instancia se resuelve en un proceso aparte (14 a la vez), y se reporta el tiempo de CADA resolución sumado, no el
reloj de pared, para que el costo por instancia no se subestime por el paralelismo.
"""
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from ortools.constraint_solver import pywrapcp, routing_enums_pb2

from . import base_cvrp as bc

ESCALA = 10 ** 6


def _parametros(limite):
    p = pywrapcp.DefaultRoutingSearchParameters()
    p.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    p.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    p.time_limit.FromMilliseconds(int(limite * 1000))
    return p


def _recorridos(manager, routing, solucion, vehiculos):
    rutas = []
    for v in range(vehiculos):
        i, ruta = routing.Start(v), []
        while not routing.IsEnd(i):
            ruta.append(manager.IndexToNode(i))
            i = solucion.Value(routing.NextVar(i))
        rutas.append(ruta)
    return rutas


def _resolver_tsp(args):
    D, limite = args
    D = D.tolist()                      # la matriz se registra completa: sin callbacks de Python, mucho más rápido
    n = len(D)
    t = time.perf_counter()
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)
    cb = routing.RegisterTransitMatrix(D)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    solucion = routing.SolveWithParameters(_parametros(limite))
    if solucion is None:
        raise RuntimeError("OR-Tools no encontró solución")
    return _recorridos(manager, routing, solucion, 1)[0], time.perf_counter() - t


def _resolver_cvrp(args):
    D, dem, capacidad, vehiculos, limite = args
    D, dem = D.tolist(), dem.tolist()
    N = len(D)
    t = time.perf_counter()
    manager = pywrapcp.RoutingIndexManager(N, vehiculos, 0)
    routing = pywrapcp.RoutingModel(manager)
    cb = routing.RegisterTransitMatrix(D)
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    carga = routing.RegisterUnaryTransitVector(dem)
    routing.AddDimensionWithVehicleCapacity(carga, 0, [int(capacidad)] * vehiculos, True, "capacidad")
    solucion = routing.SolveWithParameters(_parametros(limite))
    if solucion is None:
        raise RuntimeError("OR-Tools no encontró solución")
    rutas = [r[1:] for r in _recorridos(manager, routing, solucion, vehiculos) if len(r) > 1]
    return rutas, time.perf_counter() - t


def _trabajadores(trabajadores):
    return trabajadores or max(1, (os.cpu_count() or 2) - 4)


def ortools_tsp(d, limite, escala=ESCALA, trabajadores=None):
    """d [B, n, n] (CPU) -> (rutas [B, n] como tensor, segundos de resolución sumados sobre las B instancias)."""
    D = np.rint(d.double().numpy() * escala).astype(np.int64)
    with ProcessPoolExecutor(_trabajadores(trabajadores)) as ex:
        salida = list(ex.map(_resolver_tsp, [(D[b], limite) for b in range(len(D))], chunksize=1))
    rutas = torch.tensor([s[0] for s in salida], dtype=torch.long)
    assert (rutas.sort(1).values == torch.arange(d.shape[1])).all(), "ruta de OR-Tools incompleta"
    return rutas, float(sum(s[1] for s in salida))


def ortools_cvrp(D, dem, capacidad, limite, trabajadores=None):
    """D [B, N, N] float64 (nodo 0 = depósito), dem [B, N] con la capacidad = 1 -> ([costo por instancia], segundos sumados).
    El número de vehículos disponibles es el mínimo posible más cuatro (los que no se usan no cuestan)."""
    B, N, _ = D.shape
    dem_entera = np.rint(dem * capacidad).astype(np.int64)
    Dint = np.rint(D * ESCALA).astype(np.int64)
    trabajos = [(Dint[b], dem_entera[b], capacidad, math.ceil(dem_entera[b].sum() / capacidad) + 4, limite) for b in range(B)]
    with ProcessPoolExecutor(_trabajadores(trabajadores)) as ex:
        salida = list(ex.map(_resolver_cvrp, trabajos, chunksize=1))
    costos = []
    for b, (rutas, _) in enumerate(salida):
        assert sorted(c for r in rutas for c in r) == list(range(1, N)), "ruta de OR-Tools incompleta"
        assert all(dem[b][r].sum() <= 1 + 1e-4 for r in rutas), "ruta de OR-Tools pasada de capacidad"
        costos.append(bc.costo(D[b], rutas))
    return np.array(costos), float(sum(s[1] for s in salida))
