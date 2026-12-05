"""Entrenamiento con REINFORCE, línea base de la media de K muestras y currículo de tamaños (propuesta, 4.4).

Solo se entrena con puntos uniformes y con n <= 50; las distribuciones no vistas (agrupadas, densidad variable,
ciudad real) y los tamaños n = 100 y 200 se miden después, en la evaluación (propuesta, 6.8).

    python -m atencion.entrenar tsp          # unos 50 min en una RTX 5070 Ti
    python -m atencion.entrenar cvrp
"""
import argparse
import json
import math
import time

import torch

from . import datos
from .base import longitud
from .modelo import ModeloAtencion
from .referencia import mejor_conocida

MODELOS = datos.RAIZ / "modelos"
RESULTADOS = datos.RAIZ / "resultados"
ETAPAS = {"tsp": [(10, 1000), (20, 2000), (30, 2500), (40, 3000), (50, 4500)],
          "cvrp": [(10, 1000), (20, 2500), (30, 3000), (50, 5000)]}
SEMILLA_VALIDACION = 12345


def dispositivo():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def lote_de_entrenamiento(problema, n, B, dev):
    """Instancias uniformes nuevas en cada paso. En el CVRP el nodo 0 es el depósito y las demandas van entre la
    capacidad (así la capacidad vale 1)."""
    p = torch.rand(B, n if problema == "tsp" else n + 1, 2, device=dev)
    if problema == "tsp":
        return p, None
    dem = torch.randint(1, 10, (B, n + 1), device=dev).float() / datos.capacidad(n)
    dem[:, 0] = 0
    return p, dem


def instancias(problema, distribucion, n, cantidad, semilla, dev):
    """(puntos, demandas normalizadas o None) de un conjunto fijo; en el CVRP el nodo 0 es el depósito."""
    if problema == "tsp":
        return datos.puntos(distribucion, n, cantidad, semilla, dev), None
    p = datos.puntos(distribucion, n + 1, cantidad, semilla, dev)
    return p, datos.demandas(n, cantidad, semilla, dev) / datos.capacidad(n)


@torch.no_grad()
def validar(modelo, problema, n, dev, cantidad=300):
    """Largo medio de la decodificación greedy en un conjunto fijo de validación y, en el TSP, su gap medio contra
    la referencia (exacta si n <= 20, ILS si no; se calcula una vez y se guarda)."""
    modelo.eval()
    p, dem = instancias(problema, "uniforme", n, cantidad, SEMILLA_VALIDACION, dev)
    _, largo, _ = modelo(p, dem, K=1, muestrear=False)
    modelo.train()
    largo = largo[:, 0]
    if problema != "tsp":
        return {"largo_val": largo.mean().item()}
    archivo = RESULTADOS / f"ref_validacion_tsp_n{n}.pt"
    if archivo.exists():
        ref = torch.load(archivo).to(dev)
    else:
        ref = mejor_conocida(datos.distancias(p), iteraciones=200)
        RESULTADOS.mkdir(exist_ok=True)
        torch.save(ref.cpu(), archivo)
    return {"largo_val": largo.mean().item(), "gap_val": ((largo - ref) / ref).mean().item() * 100}


def paso_estandar(modelo, problema, n, B, K, dev):
    """Un lote de instancias uniformes nuevas con K rutas muestreadas por instancia: (costo [B, K], log-prob [B, K])."""
    p, dem = lote_de_entrenamiento(problema, n, B, dev)
    _, largo, logp = modelo(p, dem, K=K, muestrear=True)
    return largo, logp


def entrenar(problema, etapas=None, K=16, B=256, lr=3e-4, semilla=0, escala=1.0, guardar=None, avisar=print,
             modelo=None, paso_fn=paso_estandar, validar_fn=validar, extra_guardado=None):
    """`modelo`, `paso_fn` y `validar_fn` se cambian solo para el TSP con tiempo (atencion/tiempo.py)."""
    dev = dispositivo()
    torch.manual_seed(semilla)
    etapas = [(n, max(1, int(pasos * escala))) for n, pasos in (etapas or ETAPAS[problema])]
    total = sum(p for _, p in etapas)
    modelo = modelo or ModeloAtencion(problema).to(dev)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    calentamiento = min(200, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / calentamiento) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(s / total, 1.0)))))
    historial, paso, t0 = [], 0, time.time()
    for n, pasos in etapas:
        acumulado = []
        for i in range(pasos):
            largo, logp = paso_fn(modelo, problema, n, B, K, dev)
            ventaja = (largo - largo.mean(1, keepdim=True)).detach()       # línea base: la media de las K muestras
            perdida = (ventaja * logp).mean()
            opt.zero_grad(set_to_none=True)
            perdida.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            opt.step()
            sched.step()
            paso += 1
            acumulado.append(largo.mean().item())
            if (i + 1) % 250 == 0 or i + 1 == pasos:
                fila = {"paso": paso, "n": n, "largo_muestras": sum(acumulado) / len(acumulado),
                        "lr": sched.get_last_lr()[0], "segundos": time.time() - t0, **validar_fn(modelo, problema, n, dev)}
                acumulado = []
                historial.append(fila)
                avisar(json.dumps(fila))
        if guardar:
            torch.save({"estado": modelo.state_dict(), "problema": problema, "historial": historial,
                        "etapas": etapas, **(extra_guardado or {})}, guardar)
    return modelo, historial


def cargar(problema, dev=None, ruta=None):
    dev = dev or dispositivo()
    ckpt = torch.load(ruta or MODELOS / f"{problema}.pt", map_location=dev)
    modelo = ModeloAtencion(problema).to(dev)
    modelo.load_state_dict(ckpt["estado"])
    return modelo.eval()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("problema", choices=("tsp", "cvrp"))
    a.add_argument("--escala", type=float, default=1.0, help="multiplica los pasos de cada etapa")
    a.add_argument("--semilla", type=int, default=0)
    args = a.parse_args()
    MODELOS.mkdir(exist_ok=True)
    RESULTADOS.mkdir(exist_ok=True)
    registro = open(RESULTADOS / f"entrenamiento_{args.problema}.jsonl", "w", encoding="utf-8")
    def avisar(linea):
        print(linea, flush=True)
        registro.write(linea + "\n")
        registro.flush()
    entrenar(args.problema, escala=args.escala, semilla=args.semilla, guardar=MODELOS / f"{args.problema}.pt", avisar=avisar)
