"""Figuras cualitativas: las rutas mismas (informe, 'evaluación cualitativa').

    python -m atencion.figuras_rutas

TSP: una instancia típica (gap mediano del modelo) y la peor del 5 % (percentil 95) fuera de la distribución de
entrenamiento, con la referencia, el modelo greedy y el modelo con mejor de 128 + 2-opt + Or-opt.
CVRP: la mejor solución conocida contra el modelo (mejor de 128) en dos distribuciones.
"""
import json

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import base, base_cvrp as bc, datos
from .entrenar import cargar, dispositivo, instancias
from .evaluar import TAMANOS, referencia, semilla
from .evaluar_cvrp import KS
from .evaluar_cvrp import semilla as semilla_cvrp
from .figuras import ETIQUETA, FIG, RES, _guardar

SALIDA = {"tsp": [], "cvrp": []}              # cifras que el texto del informe cita (se guardan en resultados/rutas_cualitativas.json)
COLORES = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#882255", "#44AA99"]


def _dibujar_tsp(ax, p, ruta, titulo):
    xy = p[ruta.tolist() + [int(ruta[0])]]
    ax.plot(xy[:, 0], xy[:, 1], color="#0072B2", lw=0.9, zorder=1)
    ax.scatter(p[:, 0], p[:, 1], s=7, color="#222222", zorder=2)
    ax.scatter(p[int(ruta[0]), 0], p[int(ruta[0]), 1], s=26, marker="s", color="#D55E00", zorder=3)
    lo, hi = p.min(0), p.max(0)                                       # encuadre en los puntos (las agrupadas ocupan poco del cuadrado)
    centro, mitad = (lo + hi) / 2, max(float((hi - lo).max()) / 2 * 1.08, 0.05)
    ax.set(xlim=(centro[0] - mitad, centro[0] + mitad), ylim=(centro[1] - mitad, centro[1] + mitad), aspect="equal", xticks=[], yticks=[])
    ax.set_title(titulo, fontsize=6.5)
    ax.grid(False)


@torch.no_grad()
def _mejor_de_k(modelo, p, K, dev):
    g = torch.Generator(device=dev).manual_seed(0)
    lote = max(1, min(len(p), int(6e6 // (K * p.shape[1]))))
    rutas = []
    for i in range(0, len(p), lote):
        r, largo, _ = modelo(p[i:i + lote], K=K, muestrear=True, g=g)
        rutas.append(r[torch.arange(len(largo), device=dev), largo.argmin(1)])
    return torch.cat(rutas)


@torch.no_grad()
def tsp(dev):
    modelo = cargar("tsp", dev)
    casos = [("uniforme", 50, 50), ("agrupada", 100, 95)]            # (distribución, n, percentil del gap del modelo)
    fig, ejes = plt.subplots(len(casos), 3, figsize=(6.3, 2.2 * len(casos) + 0.3))
    for fila, (dist, n, percentil) in enumerate(casos):
        cantidad = TAMANOS[n]
        p = datos.puntos(dist, n, cantidad, semilla(dist, n), dev)
        d = datos.distancias(p)
        ref = referencia(dist, n, cantidad, p, d, dev)          # la misma de la evaluación (guardada)
        r128 = _mejor_de_k(modelo, p, KS[-1], dev)
        gap = (base.longitud(d, r128) - ref) / ref * 100
        i = int((gap - np.percentile(gap.cpu().numpy(), percentil)).abs().argmin())
        d1, p1 = d[i:i + 1], p[i:i + 1]
        r_ref = base.ils(d1, 4 * 600, semilla=i)
        r_greedy = modelo(p1, K=1, muestrear=False)[0][:, 0]
        r_ls = base.busqueda_local(d1, r128[i:i + 1])
        largo_ref = float(base.longitud(d1, r_ref))
        SALIDA["tsp"].append({"distribucion": dist, "n": n, "percentil": percentil,
                              "greedy": (float(base.longitud(d1, r_greedy)) / largo_ref - 1) * 100,
                              "ls": (float(base.longitud(d1, r_ls)) / largo_ref - 1) * 100})
        for ax, (nombre, r) in zip(ejes[fila], (("Referencia (ILS)", r_ref), ("Modelo (greedy)", r_greedy), ("Modelo (mejor de 128)\n+ 2-opt + Or-opt", r_ls))):
            largo = float(base.longitud(d1, r))
            _dibujar_tsp(ax, p1[0].cpu().numpy(), r[0].cpu(), f"{nombre}\nlargo {largo:.3f} ({(largo / largo_ref - 1) * 100:+.1f} %)")
        ejes[fila, 0].set_ylabel(f"{ETIQUETA[dist]}, n = {n}\n(gap {'mediano' if percentil == 50 else 'del percentil %d' % percentil} del modelo)", fontsize=7)
    fig.tight_layout(h_pad=2.2)                                       # los títulos de tres líneas no deben tocar el eje de arriba
    _guardar(fig, "rutas_tsp.pdf")


@torch.no_grad()
def cvrp(dev):
    modelo = cargar("cvrp", dev)
    fig, ejes = plt.subplots(2, 2, figsize=(6.3, 5.6))
    for fila, (dist, n) in enumerate((("uniforme", 50), ("agrupada", 50))):
        p, dem = instancias("cvrp", dist, n, 50, semilla_cvrp(dist, n), dev)
        D = datos.distancias(p).cpu().numpy().astype(np.float64)
        dm = dem.cpu().numpy().astype(np.float64)
        g = torch.Generator(device=dev).manual_seed(0)
        ruta, largo, _ = modelo(p, dem, K=KS[-1], muestrear=True, g=g)
        m = largo.argmin(1)
        modelo_rutas = bc.rutas_del_modelo(ruta[torch.arange(len(m)), m][0].cpu().numpy(), n)
        c_ref, ref_rutas = bc.mejor_conocida_cvrp(D[0], dm[0], reinicios=30)
        xy = p[0].cpu().numpy()
        for ax, (titulo, rutas) in zip(ejes[fila], (("Mejor conocida", ref_rutas), ("Modelo (mejor de 128)", modelo_rutas))):
            for k, r in enumerate(rutas):
                trazo = xy[[0] + r + [0]]
                ax.plot(trazo[:, 0], trazo[:, 1], color=COLORES[k % len(COLORES)], lw=1.1, zorder=1)
            ax.scatter(xy[1:, 0], xy[1:, 1], s=8, color="#222222", zorder=2)
            ax.scatter(xy[0, 0], xy[0, 1], s=40, marker="s", color="#D55E00", zorder=3)
            c = bc.costo(D[0], rutas)
            SALIDA["cvrp"].append({"distribucion": dist, "n": n, "metodo": titulo, "vehiculos": len(rutas), "gap": (c / c_ref - 1) * 100})
            ax.set(title=f"{titulo}: {len(rutas)} vehículos, recorrido {c:.2f} ({(c / c_ref - 1) * 100:+.1f} %)", xticks=[], yticks=[],
                   xlim=(-0.03, 1.03), ylim=(-0.03, 1.03), aspect="equal")
            ax.title.set_fontsize(7)
            ax.grid(False)
        ejes[fila, 0].set_ylabel(f"{ETIQUETA[dist]}, n = {n}", fontsize=7)
    fig.tight_layout()
    _guardar(fig, "rutas_cvrp.pdf")


if __name__ == "__main__":
    dev = dispositivo()
    tsp(dev)
    cvrp(dev)
    (RES / "rutas_cualitativas.json").write_text(json.dumps(SALIDA, ensure_ascii=False, indent=1), encoding="utf-8")
