"""TSP bicriterio: distancia y tiempo (propuesta, 4.2 y 4.3).

El costo de cada tramo es  c_ij = (1 - λ)·d_ij + λ·t_ij  con d la distancia y t el tiempo de viaje; λ en [0, 1] es el
peso del tiempo (α = 1 - λ y β = λ de la propuesta). Un solo modelo recibe λ como rasgo de cada nodo y se entrena con
λ al azar, así que una misma red arma rutas para cualquier compromiso entre distancia y tiempo y se recorre el
frente de Pareto cambiando λ.

El tiempo sale de una matriz de velocidades SINTÉTICA: el centro del cuadrado es lento (tráfico) y la periferia
rápida, t_ij = d_ij·(1/v_i + 1/v_j)/2. En una aplicación real las velocidades vendrían de OSRM u OpenStreetMap.

    python -m atencion.tiempo entrenar --escala 1
    python -m atencion.tiempo evaluar
"""
import argparse
import json

import numpy as np
import torch

from . import base, datos, estadistica
from .entrenar import MODELOS, RESULTADOS, dispositivo, entrenar
from .modelo import ModeloAtencion
from .referencia import ITERACIONES_ILS, N_EXACTO, mejor_conocida

ETAPAS = [(10, 1000), (20, 2000), (30, 2000), (50, 3500)]
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
SEMILLA_VALIDACION = 12345


def velocidad(p):
    """Velocidad relativa en cada punto de [B, n, 2]: 0.35 en el centro del cuadrado, hacia 1 en la periferia."""
    r2 = ((p - 0.5) ** 2).sum(-1)
    return 0.35 + 0.65 * (1 - torch.exp(-r2 / 0.08))


def matrices(p):
    """(distancia [B, n, n], tiempo [B, n, n])."""
    d = datos.distancias(p)
    lento = 1.0 / velocidad(p)
    return d, d * (lento[:, :, None] + lento[:, None, :]) / 2


def costo(d, t, lam):
    """c = (1 - λ)·d + λ·t, con lam de forma [B]."""
    lam = lam[:, None, None]
    return (1 - lam) * d + lam * t


def rasgos(p, lam):
    """[B, n, 2]: velocidad del nodo y peso del tiempo (el mismo en todos los nodos de la instancia)."""
    v = velocidad(p)
    return torch.stack([v, lam[:, None].expand_as(v)], -1)


def largo_matriz(C, ruta):
    """Costo de rutas cerradas ruta [B, K, n] en la matriz C [B, n, n]."""
    b = torch.arange(C.shape[0], device=C.device)[:, None, None]
    return C[b, ruta, ruta.roll(-1, -1)].sum(-1)


def paso_tiempo(modelo, problema, n, B, K, dev):
    p = torch.rand(B, n, 2, device=dev)
    lam = torch.rand(B, device=dev)
    d, t = matrices(p)
    ruta, _, logp = modelo(p, K=K, muestrear=True, rasgos=rasgos(p, lam))
    return largo_matriz(costo(d, t, lam), ruta), logp


@torch.no_grad()
def validar_tiempo(modelo, problema, n, dev, cantidad=300):
    modelo.eval()
    p = datos.puntos("uniforme", n, cantidad, SEMILLA_VALIDACION, dev)
    lam = torch.full((cantidad,), 0.5, device=dev)
    d, t = matrices(p)
    ruta, _, _ = modelo(p, K=1, muestrear=False, rasgos=rasgos(p, lam))
    modelo.train()
    return {"costo_val_lambda_0.5": largo_matriz(costo(d, t, lam), ruta).mean().item()}


def nuevo_modelo(dev):
    return ModeloAtencion("tsp", extra=2).to(dev)


def cargar_tiempo(dev=None, ruta=None):
    dev = dev or dispositivo()
    ckpt = torch.load(ruta or MODELOS / "tsp_tiempo.pt", map_location=dev)
    modelo = nuevo_modelo(dev)
    modelo.load_state_dict(ckpt["estado"])
    return modelo.eval()


@torch.no_grad()
def _rutas_modelo(modelo, p, lam, K, muestrear, C, dev, lote=None, con_rasgos=True):
    """Rutas [B, n] del modelo con peso de tiempo `lam`: la única si K = 1, la de menor costo C entre K muestras si no."""
    B, n, _ = p.shape
    lote = lote or max(1, min(B, int(6e6 // (K * n))))
    g = torch.Generator(device=dev).manual_seed(0)
    salida = []
    for i in range(0, B, lote):
        ruta, _, _ = modelo(p[i:i + lote], K=K, muestrear=muestrear, g=g,
                            rasgos=rasgos(p[i:i + lote], lam[i:i + lote]) if con_rasgos else None)
        mejor = largo_matriz(C[i:i + lote], ruta).argmin(1)
        salida.append(ruta[torch.arange(len(mejor), device=dev), mejor])
    return torch.cat(salida)


@torch.no_grad()
def evaluar(modelo, modelo_distancia, n, cantidad, distribucion="uniforme", lambdas=LAMBDAS, semilla=4000, avisar=print):
    """Gap contra la mejor referencia (exacta si n <= 20, ILS si no) del costo c para cada λ, y los pares
    (distancia, tiempo) de cada método, que dibujan el frente de Pareto."""
    dev = next(modelo.parameters()).device
    p = datos.puntos(distribucion, n, cantidad, semilla + n, dev)
    d, t = matrices(p)
    filas, pareto, crudos = [], {}, {}
    for lam_valor in lambdas:
        lam = torch.full((cantidad,), lam_valor, device=dev)
        C = costo(d, t, lam)
        ref_ruta = base.ils(C, ITERACIONES_ILS.get(n, 6 * n)) if n > N_EXACTO else None
        ref = mejor_conocida(C) if ref_ruta is None else base.longitud(C, ref_ruta)
        nn_ = base.vecino_mas_cercano(C)
        rutas = {"Vecino más cercano": nn_,
                 "2-opt + Or-opt": base.busqueda_local(C, nn_),
                 "Modelo de distancia (ignora el tiempo)": _rutas_modelo(modelo_distancia, p, lam, 1, False, C, dev, con_rasgos=False) if modelo_distancia else None,
                 "Modelo con tiempo (greedy)": _rutas_modelo(modelo, p, lam, 1, False, C, dev)}
        mejor128 = _rutas_modelo(modelo, p, lam, 128, True, C, dev)
        rutas["Modelo con tiempo (mejor de 128)"] = mejor128
        rutas["Modelo con tiempo (mejor de 128) + 2-opt + Or-opt"] = base.busqueda_local(C, mejor128)
        rutas = {k: v for k, v in rutas.items() if v is not None}
        for nombre, ruta in rutas.items():
            c = base.longitud(C, ruta)
            gap = (c - ref) / ref * 100
            crudos[f"{lam_valor}|{nombre}"] = gap.cpu().numpy().astype("float32")
            filas.append({"lambda": lam_valor, "metodo": nombre, **estadistica.resumen(gap),
                          "distancia_media": float(base.longitud(d, ruta).mean()),
                          "tiempo_medio": float(base.longitud(t, ruta).mean())})
        if ref_ruta is not None:
            filas.append({"lambda": lam_valor, "metodo": "Referencia (ILS)", "distancia_media": float(base.longitud(d, ref_ruta).mean()),
                          "tiempo_medio": float(base.longitud(t, ref_ruta).mean())})
        avisar(f"n={n} λ={lam_valor}: " + ", ".join(f"{f['metodo']} {f['media']:.2f} %" for f in filas if f["lambda"] == lam_valor and "media" in f))
    return {"n": n, "instancias": cantidad, "distribucion": distribucion, "filas": filas}, crudos


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("accion", choices=("entrenar", "evaluar"))
    a.add_argument("--escala", type=float, default=1.0)
    a.add_argument("--rapido", action="store_true")
    args = a.parse_args()
    dev = dispositivo()
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    if args.accion == "entrenar":
        registro = open(RESULTADOS / "entrenamiento_tsp_tiempo.jsonl", "w", encoding="utf-8")

        def avisar(linea):
            print(linea, flush=True)
            registro.write(linea + "\n")
            registro.flush()
        entrenar("tsp", etapas=ETAPAS, escala=args.escala, guardar=MODELOS / "tsp_tiempo.pt", avisar=avisar,
                 modelo=nuevo_modelo(dev), paso_fn=paso_tiempo, validar_fn=validar_tiempo, extra_guardado={"extra": 2})
    else:
        from .entrenar import cargar
        modelo = cargar_tiempo(dev)
        distancia = cargar("tsp", dev)
        resultados, crudos = [], {}
        for n, cantidad in (((20, 100),) if args.rapido else ((20, 500), (50, 300), (100, 100))):
            r, c = evaluar(modelo, distancia, n, cantidad)
            resultados.append(r)
            crudos.update({f"{n}|{k}": v for k, v in c.items()})
        sufijo = "_rapido" if args.rapido else ""
        np.savez_compressed(RESULTADOS / f"tsp_tiempo{sufijo}_gaps.npz", **crudos)
        (RESULTADOS / f"tsp_tiempo{sufijo}.json").write_text(json.dumps(resultados, ensure_ascii=False, indent=1), encoding="utf-8")
