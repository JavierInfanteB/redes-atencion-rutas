import itertools
import unittest

import numpy as np
import torch

from atencion import base_cvrp as bc
from atencion import datos


def instancia(n, semilla):
    p = datos.puntos("uniforme", n + 1, 1, semilla, torch.device("cpu"))
    D = datos.distancias(p)[0].numpy().astype(np.float64)
    dem = np.concatenate([[0.0], datos.demandas(n, 1, semilla, torch.device("cpu"))[0, 1:].numpy() / datos.capacidad(n)])
    return D, dem


def es_valida(rutas, dem, n):
    clientes = sorted(c for r in rutas for c in r)
    return clientes == list(range(1, n + 1)) and all(dem[r].sum() <= 1 + 1e-5 for r in rutas)


def optimo_por_fuerza_bruta(D, dem, n):
    """Mejor partición de cada permutación en rutas (Beasley): exacto para n chico."""
    mejor = float("inf")
    for perm in itertools.permutations(range(1, n + 1)):
        dp = [0.0] + [float("inf")] * n
        for k in range(1, n + 1):
            for j in range(k):
                tramo = perm[j:k]
                if dem[list(tramo)].sum() <= 1 + bc.EPS:
                    dp[k] = min(dp[k], dp[j] + bc.costo(D, [list(tramo)]))
        mejor = min(mejor, dp[n])
    return mejor


class Cvrp(unittest.TestCase):
    def test_todas_las_construcciones_atienden_a_cada_cliente_una_vez_dentro_de_la_capacidad(self):
        for s in range(5):
            D, dem = instancia(20, s)
            self.assertTrue(es_valida(bc.vecino_mas_cercano_cvrp(D, dem), dem, 20))
            self.assertTrue(es_valida(bc.ahorros(D, dem), dem, 20))
            self.assertTrue(es_valida(bc.ahorros(D, dem, 0.3, np.random.default_rng(s)), dem, 20))

    def test_los_ahorros_le_ganan_al_vecino_mas_cercano(self):
        cn = ca = 0.0
        for s in range(20):
            D, dem = instancia(30, s)
            cn += bc.costo(D, bc.vecino_mas_cercano_cvrp(D, dem))
            ca += bc.costo(D, bc.ahorros(D, dem))
        self.assertLess(ca, cn)

    def test_la_busqueda_local_nunca_empeora_y_deja_la_solucion_valida(self):
        for s in range(10):
            D, dem = instancia(30, s)
            antes = bc.ahorros(D, dem)
            despues = bc.busqueda_local(D, dem, antes)
            self.assertTrue(es_valida(despues, dem, 30))
            self.assertLessEqual(bc.costo(D, despues), bc.costo(D, antes) + 1e-9)

    def test_dos_opt_dentro_de_la_ruta_arregla_una_ruta_cruzada(self):
        D = np.array([[0, 1, 2, 3, 4], [1, 0, 1, 2, 3], [2, 1, 0, 1, 2], [3, 2, 1, 0, 1], [4, 3, 2, 1, 0]], float)
        dem = np.array([0, .1, .1, .1, .1])
        rutas = bc.busqueda_local(D, dem, [[1, 3, 2, 4]])
        self.assertEqual(rutas, [[1, 2, 3, 4]])

    def test_con_reinicios_se_acerca_al_optimo_exacto_en_instancias_chicas(self):
        brecha = []
        for s in range(6):
            D, dem = instancia(7, s)
            exacto = optimo_por_fuerza_bruta(D, dem, 7)
            c, rutas = bc.mejor_conocida_cvrp(D, dem, reinicios=10)
            self.assertTrue(es_valida(rutas, dem, 7))
            self.assertGreaterEqual(c, exacto - 1e-9)
            brecha.append((c - exacto) / exacto * 100)
        self.assertLess(np.mean(brecha), 3.0)

    def test_rutas_del_modelo_parte_la_secuencia_en_cada_regreso_al_deposito(self):
        self.assertEqual(bc.rutas_del_modelo([0, 3, 1, 0, 2, 0, 0, 4, 5, 0, 0, 0], 5), [[3, 1], [2], [4, 5]])


if __name__ == "__main__":
    unittest.main()
