import unittest

import torch

from atencion import base, datos, tiempo
from atencion.entrenar import entrenar
from atencion.modelo import ModeloAtencion

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Tiempo(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.p = datos.puntos("uniforme", 12, 6, 0, DEV)

    def test_la_velocidad_es_lenta_al_centro_y_rapida_en_la_periferia(self):
        v = tiempo.velocidad(torch.tensor([[[0.5, 0.5], [0.0, 0.0], [1.0, 1.0]]]))
        self.assertAlmostEqual(float(v[0, 0]), 0.35, places=5)
        self.assertGreater(float(v[0, 1]), 0.9)
        self.assertTrue(bool((v > 0.3).all() and (v <= 1.0).all()))

    def test_el_tiempo_es_simetrico_y_nunca_menor_que_la_distancia(self):
        d, t = tiempo.matrices(self.p)
        self.assertTrue(torch.allclose(t, t.transpose(1, 2)))
        self.assertTrue(bool((t >= d - 1e-6).all()))

    def test_lambda_0_es_solo_distancia_y_lambda_1_solo_tiempo(self):
        d, t = tiempo.matrices(self.p)
        self.assertTrue(torch.allclose(tiempo.costo(d, t, torch.zeros(6, device=DEV)), d))
        self.assertTrue(torch.allclose(tiempo.costo(d, t, torch.ones(6, device=DEV)), t))

    def test_el_costo_de_una_ruta_con_la_matriz_coincide_con_el_de_base(self):
        d, t = tiempo.matrices(self.p)
        C = tiempo.costo(d, t, torch.full((6,), 0.3, device=DEV))
        ruta = torch.stack([torch.randperm(12, device=DEV) for _ in range(6)])
        self.assertTrue(torch.allclose(tiempo.largo_matriz(C, ruta[:, None])[:, 0], base.longitud(C, ruta), atol=1e-5))

    def test_el_modelo_con_rasgos_arma_rutas_validas_y_sin_rasgos_sigue_igual(self):
        m = ModeloAtencion("tsp", extra=2).to(DEV)
        lam = torch.full((6,), 0.5, device=DEV)
        ruta, _, logp = m(self.p, K=3, rasgos=tiempo.rasgos(self.p, lam))
        self.assertTrue(bool((ruta.sort(2).values == torch.arange(12, device=DEV)).all()))
        self.assertTrue(bool(torch.isfinite(logp).all()))
        self.assertEqual(sum(x.numel() for x in ModeloAtencion("tsp").parameters()) + 2 * 128,
                         sum(x.numel() for x in m.parameters()))

    def test_unos_cientos_de_pasos_bastan_para_bajar_el_costo_con_tiempo(self):
        modelo, hist = entrenar("tsp", etapas=[(10, 250)], K=8, B=128, avisar=lambda *_: None, modelo=tiempo.nuevo_modelo(DEV),
                                paso_fn=tiempo.paso_tiempo, validar_fn=tiempo.validar_tiempo)
        p = datos.puntos("uniforme", 10, 200, 3, DEV)
        lam = torch.full((200,), 0.5, device=DEV)
        d, t = tiempo.matrices(p)
        C = tiempo.costo(d, t, lam)
        azar = torch.stack([torch.randperm(10, device=DEV) for _ in range(200)])
        ruta = modelo(p, K=1, muestrear=False, rasgos=tiempo.rasgos(p, lam))[0][:, 0]
        self.assertLess(base.longitud(C, ruta).mean().item(), 0.7 * base.longitud(C, azar).mean().item())


if __name__ == "__main__":
    unittest.main()
