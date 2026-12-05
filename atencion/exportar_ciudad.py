"""Guarda una muestra de cruces de OpenStreetMap de la CDMX (km) como datos/cdmx_cruces.npy.

Sale del grafo de calles que ya está en esta PC (16_Rutas_Trafico/datos/grafo_cdmx.pt), que a su vez viene de
OpenStreetMap (© colaboradores de OpenStreetMap, licencia ODbL). Se toman 5,000 cruces al azar: es una muestra
proporcional a la densidad de cruces, así que el centro queda más denso que la periferia.
"""
import sys
from pathlib import Path

import numpy as np
import torch

from .datos import CIUDAD, RAIZ

ORIGEN = RAIZ.parent / "16_Rutas_Trafico"


def main(cantidad=5000, semilla=0):
    sys.path.insert(0, str(ORIGEN))
    from rutas.calles import cargar_grafo
    xy = cargar_grafo().xy
    idx = torch.randperm(len(xy), generator=torch.Generator().manual_seed(semilla))[:cantidad]
    CIUDAD.parent.mkdir(exist_ok=True)
    np.save(CIUDAD, xy[idx].numpy().astype(np.float32))
    print(f"{cantidad} cruces guardados en {Path(CIUDAD)}")


if __name__ == "__main__":
    main()
