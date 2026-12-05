import itertools
import unittest

import torch

from atencion import base, datos, referencia

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def es_permutacion(ruta):
    n = ruta.shape[1]
    return bool((ruta.sort(1).values == torch.arange(n, device=ruta.device)).all())


def fuerza_bruta(d):
    """Largo del óptimo de una instancia d [n, n] probando todas las rutas que salen del nodo 0."""
    n = len(d)
    mejor = float("inf")
    for perm in itertools.permutations(range(1, n)):
        ruta = (0,) + perm
        mejor = min(mejor, sum(float(d[ruta[i], ruta[(i + 1) % n]]) for i in range(n)))
    return mejor


class Instancias(unittest.TestCase):
    def test_las_distancias_son_simetricas_y_con_diagonal_cero_tambien_con_mas_de_25_puntos(self):
        d = datos.distancias(datos.puntos("agrupada", 60, 8, 3, torch.device("cpu")))
        self.assertTrue(torch.equal(d, d.transpose(1, 2)))
        self.assertEqual(float(d.diagonal(dim1=1, dim2=2).abs().max()), 0.0)

    def test_misma_semilla_mismas_instancias_y_otra_semilla_otras(self):
        for dist in ("uniforme", "agrupada", "variable"):
            a, b = datos.puntos(dist, 30, 5, 1), datos.puntos(dist, 30, 5, 1)
            self.assertTrue(torch.equal(a, b))
            self.assertFalse(torch.equal(a, datos.puntos(dist, 30, 5, 2)))
            self.assertEqual(tuple(a.shape), (5, 30, 2))
            self.assertTrue(bool(((a >= 0) & (a <= 1)).all()))

    def test_las_agrupadas_y_de_densidad_variable_se_amontonan_mas_que_las_uniformes(self):
        def vecino(dist):
            p = datos.puntos(dist, 100, 200, 3)
            d = datos.distancias(p) + torch.eye(100) * 9
            return d.min(2).values.mean().item()
        self.assertLess(vecino("agrupada"), 0.7 * vecino("uniforme"))
        self.assertLess(vecino("variable"), 0.9 * vecino("uniforme"))

    def test_las_demandas_son_enteras_de_1_a_9_y_el_deposito_no_pide(self):
        dem = datos.demandas(20, 50, 0)
        self.assertEqual(float(dem[:, 0].abs().sum()), 0.0)
        self.assertTrue(bool(((dem[:, 1:] >= 1) & (dem[:, 1:] <= 9) & (dem[:, 1:] == dem[:, 1:].round())).all()))
        self.assertEqual(datos.capacidad(20), 30.0)


class Heuristicas(unittest.TestCase):
    def setUp(self):
        self.d = datos.distancias(datos.puntos("uniforme", 30, 40, 0, DEV))

    def test_vecino_mas_cercano_visita_todos_una_vez_y_sale_del_cero(self):
        ruta = base.vecino_mas_cercano(self.d)
        self.assertTrue(es_permutacion(ruta))
        self.assertTrue(bool((ruta[:, 0] == 0).all()))

    def test_el_largo_de_un_cuadrado_es_su_perimetro(self):
        p = torch.tensor([[[0., 0.], [1., 0.], [1., 1.], [0., 1.]]])
        self.assertAlmostEqual(float(base.longitud(datos.distancias(p), torch.arange(4)[None])), 4.0, places=5)

    def test_2opt_desenreda_una_ruta_con_cruce(self):
        p = torch.tensor([[[0., 0.], [1., 1.], [1., 0.], [0., 1.], [0.5, -0.5], [0.5, 1.5]]])
        d = datos.distancias(p)
        cruzada = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mejor = base.dos_opt(d, cruzada)
        self.assertLess(float(base.longitud(d, mejor)), float(base.longitud(d, cruzada)) - 1e-3)
        self.assertTrue(es_permutacion(mejor))

    def test_2opt_y_or_opt_dan_permutaciones_que_no_empeoran_y_ya_no_se_pueden_mejorar(self):
        inicial = base.vecino_mas_cercano(self.d)
        l0 = base.longitud(self.d, inicial)
        for f in (base.dos_opt, base.or_opt, base.busqueda_local):
            ruta = f(self.d, inicial)
            self.assertTrue(es_permutacion(ruta), f.__name__)
            self.assertTrue(bool((base.longitud(self.d, ruta) <= l0 + 1e-5).all()), f.__name__)
            self.assertAlmostEqual(float((base.longitud(self.d, f(self.d, ruta)) - base.longitud(self.d, ruta)).abs().max()),
                                   0.0, places=5)

    def test_la_busqueda_local_mejora_al_vecino_mas_cercano_de_verdad(self):
        l0 = base.longitud(self.d, base.vecino_mas_cercano(self.d)).mean()
        l1 = base.longitud(self.d, base.busqueda_local(self.d, base.vecino_mas_cercano(self.d))).mean()
        self.assertLess(float(l1), 0.93 * float(l0))

    def test_or_opt_mueve_un_nodo_mal_puesto(self):
        # el nodo 2 está lejos de su lugar natural en la fila de puntos
        p = torch.tensor([[[0., 0.], [1., 0.], [5., 0.], [2., 0.], [3., 0.], [4., 0.]]])
        d = datos.distancias(p)
        mala = torch.tensor([[0, 1, 2, 3, 4, 5]])
        mejor = base.or_opt(d, mala)
        self.assertLess(float(base.longitud(d, mejor)), float(base.longitud(d, mala)) - 1e-4)

    def test_la_perturbacion_conserva_la_permutacion_y_cambia_la_ruta(self):
        g = torch.Generator(device=DEV).manual_seed(0)
        ruta = base.busqueda_local(self.d, base.vecino_mas_cercano(self.d))
        nueva = base.perturbar(ruta, g)
        self.assertTrue(es_permutacion(nueva))
        self.assertGreater(float((base.longitud(self.d, nueva) - base.longitud(self.d, ruta)).abs().max()), 1e-4)


class Referencia(unittest.TestCase):
    def test_el_exacto_coincide_con_probar_todas_las_rutas(self):
        d = datos.distancias(datos.puntos("uniforme", 8, 6, 5, DEV))
        exacto = referencia.optimo_exacto(d).cpu()
        for i in range(6):
            self.assertAlmostEqual(float(exacto[i]), fuerza_bruta(d[i].cpu()), places=4)

    def test_ils_nunca_pasa_del_exacto_y_casi_siempre_lo_alcanza_en_n_10(self):
        d = datos.distancias(datos.puntos("agrupada", 10, 60, 2, DEV))
        exacto = referencia.optimo_exacto(d)
        ruta = base.ils(d, 40)
        largo = base.longitud(d, ruta)
        self.assertTrue(bool((largo >= exacto - 1e-4).all()))
        self.assertGreaterEqual(float((largo <= exacto + 1e-4).float().mean()), 0.95)

    def test_ils_mejora_o_iguala_a_la_busqueda_local_sola(self):
        d = datos.distancias(datos.puntos("uniforme", 30, 30, 4, DEV))
        sola = base.longitud(d, base.busqueda_local(d, base.vecino_mas_cercano(d)))
        self.assertTrue(bool((base.longitud(d, base.ils(d, 30)) <= sola + 1e-5).all()))

    def test_mejor_conocida_usa_el_exacto_hasta_n_20(self):
        d = datos.distancias(datos.puntos("uniforme", 12, 4, 0, DEV))
        self.assertTrue(torch.allclose(referencia.mejor_conocida(d), referencia.optimo_exacto(d)))


if __name__ == "__main__":
    unittest.main()
