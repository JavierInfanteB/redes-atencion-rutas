import unittest

import numpy as np
import torch

from atencion import base
from atencion.evaluar_tsplib import distancias_tsplib, leer, optimos, unitario


class Tsplib(unittest.TestCase):
    def test_todas_las_instancias_se_leen_completas_y_tienen_optimo(self):
        for nombre in optimos():
            xy = leer(nombre)                              # leer() ya comprueba DIMENSION y EUC_2D
            self.assertEqual(xy.shape[1], 2)
            self.assertGreaterEqual(len(xy), 51)

    def test_la_distancia_se_redondea_como_en_tsplib(self):
        d = distancias_tsplib(leer("berlin52"))[0]
        self.assertEqual(float(d[0, 1]), 666.0)            # (565,575)-(25,185): raíz de 443 700 = 666.11
        self.assertTrue(torch.equal(d, d.T))
        self.assertEqual(float(d.diagonal().abs().max()), 0.0)

    def test_ninguna_ruta_baja_del_optimo_publicado(self):
        # si la métrica o la lectura estuvieran mal, una búsqueda local encontraría rutas «mejores que el óptimo»
        for nombre in ("eil51", "berlin52"):
            d = distancias_tsplib(leer(nombre))
            ruta = base.ils(d, 150)
            self.assertGreaterEqual(float(base.longitud(d, ruta)[0]), optimos()[nombre])
            self.assertLess(float(base.longitud(d, ruta)[0]), optimos()[nombre] * 1.05)

    def test_la_escala_unitaria_no_deforma(self):
        xy = leer("kroA100")
        p = unitario(xy)[0].numpy()
        self.assertAlmostEqual(float(p.min()), 0.0, places=6)
        self.assertAlmostEqual(float(p.max()), 1.0, places=6)
        r = (xy[:, 0].max() - xy[:, 0].min()) / (xy[:, 1].max() - xy[:, 1].min())
        self.assertAlmostEqual(float((p[:, 0].max() - p[:, 0].min()) / (p[:, 1].max() - p[:, 1].min())), float(r), places=4)


if __name__ == "__main__":
    unittest.main()
