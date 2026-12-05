import unittest

import numpy as np
import torch

from atencion import datos, estadistica
from atencion.evaluar import metodos
from atencion.modelo import ModeloAtencion
from atencion.referencia import mejor_conocida

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Estadistica(unittest.TestCase):
    def test_resumen_de_una_distribucion_conocida(self):
        r = estadistica.resumen(np.arange(101, dtype=float), bootstrap=2000)
        self.assertAlmostEqual(r["media"], 50.0)
        self.assertAlmostEqual(r["mediana"], 50.0)
        self.assertAlmostEqual(r["media_recortada"], 50.0)
        self.assertAlmostEqual(r["iqr"], 50.0)
        self.assertAlmostEqual(r["p90"], 90.0)
        self.assertAlmostEqual(r["p95"], 95.0)
        self.assertLess(r["ic_media"][0], 50.0)
        self.assertGreater(r["ic_media"][1], 50.0)
        self.assertAlmostEqual(r["en_el_optimo"], 100 / 101)

    def test_la_media_recortada_no_se_deja_llevar_por_los_extremos(self):
        gap = np.concatenate([np.ones(98), [500.0, 600.0]])
        r = estadistica.resumen(gap, bootstrap=500)
        self.assertGreater(r["media"], 10)
        self.assertAlmostEqual(r["media_recortada"], 1.0)
        self.assertAlmostEqual(r["mediana"], 1.0)

    def test_el_bootstrap_es_reproducible_y_el_ic_se_estrecha_con_mas_instancias(self):
        rng = np.random.default_rng(0)
        chico, grande = rng.exponential(2, 50), rng.exponential(2, 5000)
        a, b = estadistica.resumen(chico, bootstrap=1000), estadistica.resumen(chico, bootstrap=1000)
        self.assertEqual(a["ic_media"], b["ic_media"])
        ancho = lambda r: r["ic_media"][1] - r["ic_media"][0]
        self.assertLess(ancho(estadistica.resumen(grande, bootstrap=1000)), ancho(a))

    def test_la_diferencia_pareada_detecta_una_diferencia_constante(self):
        base = np.random.default_rng(1).exponential(2, 200)
        d = estadistica.diferencia_pareada(base + 1.0, base, bootstrap=1000)
        self.assertAlmostEqual(d["diferencia"], 1.0)
        self.assertAlmostEqual(d["ic"][0], 1.0)
        self.assertAlmostEqual(d["ic"][1], 1.0)


class Metodos(unittest.TestCase):
    def test_ningun_metodo_le_gana_al_optimo_exacto_y_todos_devuelven_una_ruta_por_instancia(self):
        torch.manual_seed(0)
        p = datos.puntos("agrupada", 10, 24, 5, DEV)
        d = datos.distancias(p)
        ref = mejor_conocida(d)
        modelo = ModeloAtencion("tsp").to(DEV).eval()
        salida = metodos(modelo, p, d, DEV)
        self.assertIn("Modelo (mejor de 128) + 2-opt + Or-opt", salida)
        for nombre, (largo, segundos) in salida.items():
            self.assertEqual(tuple(largo.shape), (24,), nombre)
            self.assertGreaterEqual(float(((largo - ref) / ref).min()), -1e-5, nombre)
            self.assertGreater(segundos, 0)
        self.assertLess(float(salida["2-opt + Or-opt"][0].mean()), float(salida["Vecino más cercano"][0].mean()))


if __name__ == "__main__":
    unittest.main()
