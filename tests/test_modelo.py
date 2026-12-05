import unittest

import torch

from atencion import datos
from atencion.base import longitud
from atencion.entrenar import entrenar, instancias, lote_de_entrenamiento
from atencion.modelo import ModeloAtencion

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Tsp(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.modelo = ModeloAtencion("tsp").to(DEV)
        self.p, _ = instancias("tsp", "uniforme", 12, 6, 0, DEV)

    def test_arma_rutas_que_visitan_todos_una_vez_y_el_largo_coincide(self):
        ruta, largo, logp = self.modelo(self.p, K=5)
        self.assertEqual(tuple(ruta.shape), (6, 5, 12))
        self.assertTrue(bool((ruta[:, :, 0] == 0).all()))
        self.assertTrue(bool((ruta.sort(2).values == torch.arange(12, device=DEV)).all()))
        d = datos.distancias(self.p)
        esperado = longitud(d[:, None].expand(-1, 5, -1, -1).reshape(30, 12, 12), ruta.reshape(30, 12)).view(6, 5)
        self.assertTrue(torch.allclose(largo, esperado, atol=1e-4))
        self.assertTrue(bool(torch.isfinite(logp).all()) and bool((logp <= 0).all()))

    def test_greedy_es_determinista_y_muestrear_da_rutas_distintas(self):
        a = self.modelo(self.p, K=1, muestrear=False)[0]
        b = self.modelo(self.p, K=1, muestrear=False)[0]
        self.assertTrue(torch.equal(a, b))
        rutas = self.modelo(self.p, K=8)[0]
        self.assertGreater(len({tuple(r.tolist()) for r in rutas[0]}), 1)

    def test_la_probabilidad_de_las_rutas_sale_del_mismo_calculo_que_su_gradiente(self):
        _, largo, logp = self.modelo(self.p, K=4)
        (largo.detach() * logp).mean().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in self.modelo.parameters()
                            if p.requires_grad and p.grad is not None))
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in self.modelo.parameters() if p.grad is not None), 0)

    def test_unos_cientos_de_pasos_bastan_para_ganarle_a_una_ruta_al_azar(self):
        azar = torch.stack([torch.randperm(10, device=DEV) for _ in range(200)])
        p = datos.puntos("uniforme", 10, 200, 3, DEV)
        l_azar = longitud(datos.distancias(p), azar).mean().item()
        modelo, _ = entrenar("tsp", etapas=[(10, 300)], K=8, B=128, avisar=lambda *_: None)
        _, largo, _ = modelo(p, K=1, muestrear=False)
        self.assertLess(largo.mean().item(), 0.6 * l_azar)


class Cvrp(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.modelo = ModeloAtencion("cvrp").to(DEV)
        self.n = 15
        self.p, self.dem = instancias("cvrp", "uniforme", self.n, 8, 0, DEV)

    def test_atiende_a_todos_una_vez_sin_pasarse_de_la_capacidad_y_termina_en_el_deposito(self):
        ruta, largo, logp = self.modelo(self.p, self.dem, K=4)
        for b in range(8):
            for k in range(4):
                r = ruta[b, k].tolist()
                clientes = [x for x in r if x != 0]
                self.assertEqual(sorted(clientes), list(range(1, self.n + 1)))
                carga = 0.0
                for x in r:
                    carga = 0.0 if x == 0 else carga + float(self.dem[b, x])
                    self.assertLessEqual(carga, 1.0 + 1e-5)
                ultimo_cliente = max(i for i, x in enumerate(r) if x != 0)
                self.assertEqual(r[ultimo_cliente + 1], 0)
        self.assertTrue(bool(torch.isfinite(logp).all()))

    def test_el_largo_es_el_recorrido_del_vehiculo_incluida_la_vuelta_al_deposito(self):
        ruta, largo, _ = self.modelo(self.p, self.dem, K=2, muestrear=False)
        r = ruta[0, 0].tolist()
        fin = max(i for i, x in enumerate(r) if x != 0) + 1
        esperado = sum(float((self.p[0, r[i]] - self.p[0, r[i + 1]]).norm()) for i in range(fin))
        self.assertAlmostEqual(float(largo[0, 0]), esperado, places=4)

    def test_las_demandas_del_entrenamiento_van_entre_la_capacidad(self):
        p, dem = lote_de_entrenamiento("cvrp", 20, 64, DEV)
        self.assertEqual(float(dem[:, 0].abs().sum()), 0.0)
        self.assertLessEqual(float(dem.max()), 9 / 30 + 1e-6)
        self.assertEqual(p.shape[1], 21)


if __name__ == "__main__":
    unittest.main()
