import unittest

import numpy as np
import torch

from atencion import base, datos
from atencion.ortools_base import ortools_cvrp, ortools_tsp
from atencion.referencia import mejor_conocida
from tests.test_cvrp import instancia, optimo_por_fuerza_bruta


class OrTools(unittest.TestCase):
    def test_el_tsp_de_9_puntos_sale_optimo_y_la_ruta_es_una_permutacion(self):
        d = datos.distancias(datos.puntos("uniforme", 9, 4, 11))
        rutas, segundos = ortools_tsp(d, 0.5, trabajadores=2)
        self.assertTrue((rutas.sort(1).values == torch.arange(9)).all())
        exacto = mejor_conocida(d)
        self.assertTrue(torch.allclose(base.longitud(d, rutas), exacto, rtol=1e-4))
        self.assertGreater(segundos, 0)

    def test_el_cvrp_de_7_clientes_es_valido_y_no_baja_del_optimo_exacto(self):
        casos = [instancia(7, s) for s in range(3)]
        D = np.array([c[0] for c in casos])
        dem = np.array([c[1] for c in casos])
        costos, _ = ortools_cvrp(D, dem, int(datos.capacidad(7)), 0.5, trabajadores=2)
        for b, (Db, demb) in enumerate(casos):
            exacto = optimo_por_fuerza_bruta(Db, demb, 7)
            self.assertGreaterEqual(costos[b], exacto - 1e-6)
            self.assertLess(costos[b], exacto * 1.02)


if __name__ == "__main__":
    unittest.main()
