"""Referencia por instancia contra la que se mide todo (propuesta, punto 6.1).

- n <= 20: el óptimo exacto, por programación dinámica de Held-Karp en GPU.
- n > 20: la mejor ruta que encuentra la búsqueda local iterada (ILS) con presupuesto grande. No prueba que sea
  óptima: es una cota superior del óptimo, así que los gaps que se miden contra ella son una cota inferior de los
  gaps verdaderos. `calidad_ils` mide qué tan cerca queda del óptimo donde el óptimo se puede calcular.
"""
import torch

from .base import INF, ils, longitud

N_EXACTO = 20
ITERACIONES_ILS = {50: 600, 100: 800, 200: 1200}


def _bits(m, dev):
    masks = torch.arange(1 << m, device=dev)
    pop = sum((masks >> b) & 1 for b in range(m))
    return masks, pop


def optimo_exacto(d, lote=None):
    """Largo del óptimo para cada instancia de d [B, n, n] con n <= 20 (Held-Karp: nodo 0 de inicio)."""
    B, n, _ = d.shape
    if n > N_EXACTO:
        raise ValueError(f"el exacto solo llega a n = {N_EXACTO}")
    m = n - 1
    lote = lote or max(1, int(1.5e8 // ((1 << m) * max(m, 1))))
    salida = []
    for i in range(0, B, lote):
        salida.append(_held_karp(d[i:i + lote], m))
    return torch.cat(salida)


def _held_karp(d, m):
    B, dev = len(d), d.device
    dp = torch.full((B, 1 << m, m), INF, device=dev)
    for j in range(m):
        dp[:, 1 << j, j] = d[:, 0, j + 1]
    masks, pop = _bits(m, dev)
    sub = d[:, 1:, 1:]                                           # i -> j entre los nodos 1..n-1
    for k in range(2, m + 1):
        Mk = masks[pop == k]
        for j in range(m):
            Mj = Mk[((Mk >> j) & 1) == 1]
            previo = Mj ^ (1 << j)
            dp[:, Mj, j] = (dp[:, previo, :] + sub[:, :, j][:, None, :]).min(2).values
    return (dp[:, (1 << m) - 1, :] + d[:, 1:, 0]).min(1).values


def mejor_conocida(d, iteraciones=None, semilla=0, lote=None):
    """Largo de referencia de cada instancia de d [B, n, n]: exacto si n <= 20, ILS si no."""
    n = d.shape[1]
    if n <= N_EXACTO:
        return optimo_exacto(d)
    iteraciones = iteraciones or ITERACIONES_ILS.get(n, 6 * n)
    lote = lote or 500
    return torch.cat([longitud(d[i:i + lote], ils(d[i:i + lote], iteraciones, semilla=semilla + i))
                      for i in range(0, len(d), lote)])
