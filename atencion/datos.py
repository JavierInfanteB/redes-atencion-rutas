"""Instancias: puntos en el cuadrado unitario (uniformes, agrupados y de densidad variable), coordenadas de una
ciudad real (cruces de OpenStreetMap) y demandas para el VRP con capacidad. Todo sale de semillas fijas."""
from pathlib import Path

import numpy as np
import torch

RAIZ = Path(__file__).resolve().parent.parent
CIUDAD = RAIZ / "datos" / "cdmx_cruces.npy"          # cruces de OpenStreetMap de la CDMX, en km
DISTRIBUCIONES = ("uniforme", "agrupada", "variable", "ciudad")

# Capacidad y demanda como en Kool et al. (2019): demandas enteras de 1 a 9; capacidad según n.
CAPACIDAD = {10: 20, 20: 30, 50: 40, 100: 50, 200: 60}


def _generador(semilla):
    return torch.Generator().manual_seed(int(semilla))


def uniforme(n, cantidad, g):
    return torch.rand(cantidad, n, 2, generator=g)


def agrupada(n, cantidad, g):
    """De 3 a 8 grupos gaussianos de ancho 0.03 a 0.08; cada punto cae en un grupo al azar."""
    k = torch.randint(3, 9, (cantidad, 1), generator=g)
    grupo = (torch.rand(cantidad, n, generator=g) * k).long()
    centros = 0.15 + 0.7 * torch.rand(cantidad, 8, 2, generator=g)
    ancho = 0.03 + 0.05 * torch.rand(cantidad, 8, 1, generator=g)
    c = centros.gather(1, grupo[:, :, None].expand(-1, -1, 2))
    s = ancho.gather(1, grupo[:, :, None])
    return (c + s * torch.randn(cantidad, n, 2, generator=g)).clamp(0, 1)


def variable(n, cantidad, g):
    """Densidad variable: 30 % de fondo uniforme y 70 % repartido en 3 zonas muy densas de anchos muy distintos
    (0.02 a 0.15) y pesos distintos."""
    peso = torch.rand(cantidad, 3, generator=g) + 0.1
    peso = 0.7 * peso / peso.sum(1, keepdim=True)
    probas = torch.cat([torch.full((cantidad, 1), 0.3), peso], 1)
    comp = torch.multinomial(probas, n, replacement=True, generator=g)          # 0 = fondo, 1..3 = zonas
    centros = 0.1 + 0.8 * torch.rand(cantidad, 4, 2, generator=g)
    ancho = torch.exp(torch.log(torch.tensor(0.02)) + torch.rand(cantidad, 4, 1, generator=g) * torch.log(torch.tensor(7.5)))
    c = centros.gather(1, comp[:, :, None].expand(-1, -1, 2))
    s = ancho.gather(1, comp[:, :, None])
    zona = (c + s * torch.randn(cantidad, n, 2, generator=g)).clamp(0, 1)
    return torch.where((comp == 0)[:, :, None], torch.rand(cantidad, n, 2, generator=g), zona)


def ciudad(n, cantidad, g):
    """n cruces de la CDMX por instancia (de OpenStreetMap), escalados al cuadrado unitario sin deformar."""
    if not CIUDAD.exists():
        raise FileNotFoundError(f"falta {CIUDAD}: corre python -m atencion.exportar_ciudad")
    xy = torch.from_numpy(np.load(CIUDAD)).float()
    xy = (xy - xy.min(0).values) / (xy.max(0).values - xy.min(0).values).max()
    return xy[torch.randint(len(xy), (cantidad, n), generator=g)]


GENERADORES = {"uniforme": uniforme, "agrupada": agrupada, "variable": variable, "ciudad": ciudad}


def puntos(distribucion, n, cantidad, semilla, dispositivo="cpu"):
    """[cantidad, n, 2] en [0, 1]; misma semilla, mismas instancias en cualquier máquina."""
    return GENERADORES[distribucion](n, cantidad, _generador(semilla)).to(dispositivo)


def demandas(n, cantidad, semilla, dispositivo="cpu"):
    """[cantidad, n + 1] demandas enteras de 1 a 9 por cliente (la posición 0 es el depósito, demanda 0)."""
    g = _generador(semilla + 7919)
    d = torch.randint(1, 10, (cantidad, n + 1), generator=g).float()
    d[:, 0] = 0
    return d.to(dispositivo)


def capacidad(n):
    """Capacidad del vehículo para n clientes (interpolada si n no está en la tabla de Kool et al.)."""
    if n in CAPACIDAD:
        return float(CAPACIDAD[n])
    claves = sorted(CAPACIDAD)
    return float(np.interp(n, claves, [CAPACIDAD[k] for k in claves]))


def distancias(p):
    """Matriz de distancias exacta: simétrica y con ceros en la diagonal. cdist con su atajo por multiplicación de
    matrices (más de 25 puntos) deja errores de 1e-3 y asimetrías que hacen ciclar a las búsquedas locales."""
    return torch.cdist(p, p, compute_mode="donot_use_mm_for_euclid_dist")
