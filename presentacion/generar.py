"""Presentación (PDF 16:9, sin código ni capturas de pantalla: solo texto, tablas y gráficas).

    python -m presentacion.generar          # escribe presentacion/presentacion.pdf
    python -m presentacion.generar --vista  # además deja un PNG por diapositiva en presentacion/vista/ (para revisarlas)

Las cifras salen de resultados/*.json, igual que las del informe, y las imágenes de presentacion/imagenes/
(las deja atencion/figuras.py y atencion/figuras_rutas.py).
"""
import json
import sys
from pathlib import Path

from .diapositivas import ALTO, ANCHO, AZUL, AZUL_CLARO, GRIS, MARGEN, NARANJA, VERDE, Diapositivas

RAIZ = Path(__file__).resolve().parent.parent
IMG = RAIZ / "presentacion" / "imagenes"
RES = RAIZ / "resultados"
TITULO = "Redes de atención sobre grafos para rutas de distancia y tiempo mínimos en puntos dispersos, con evaluación distribucional"
DISTRIBUCIONES = ("uniforme", "agrupada", "variable", "ciudad")
ETIQUETA = {"uniforme": "Uniforme", "agrupada": "Agrupada", "variable": "Densidad variable", "ciudad": "Ciudad (CDMX)"}
MITAD = (ANCHO - 2 * MARGEN) / 2


def cargar(nombre):
    f = RES / nombre
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def celda(res, dist, n):
    return next(c for c in res["celdas"] if c["distribucion"] == dist and c["n"] == n)


def metodo(res, dist, n, nombre):
    return celda(res, dist, n)["metodos"][nombre]


def f2(x):
    return f"{x:.2f}"


def construir():
    tsp, cvrp, tiempo, ref = cargar("tsp.json"), cargar("cvrp.json"), cargar("tsp_tiempo.json"), cargar("referencia_calidad.json")
    d = Diapositivas()

    d.portada(TITULO, "Javier de Jesus Infante Martinez", "Procesamiento del Lenguaje Natural 2026-2 · UNAM, Facultad de Ingeniería",
              "Diciembre de 2026")

    # 2 ------------------------------------------------------------------------------------------------
    d.nueva("El problema", "Visitar puntos dispersos con distancia o tiempo mínimos")
    d.puntos([
        ("TSP:", "un vehículo debe pasar una vez por cada uno de n puntos y volver."),
        ("CVRP:", "varios vehículos salen de un depósito y no pueden pasarse de su capacidad."),
        ("Costo:", "distancia, tiempo, o una mezcla (1 − λ)·distancia + λ·tiempo."),
        ("Por qué es difícil:", "NP-difícil. Lo exacto (Concorde, LKH) es lento en instancias grandes; las heurísticas se diseñan a mano."),
        ("Idea:", "un modelo entrenado da rutas casi óptimas en milisegundos y se adapta a otras distribuciones de puntos."),
    ], ancho=MITAD + 0.4, tam=19)
    d.imagen(IMG / "distribuciones.png", MARGEN + MITAD + 0.9, 2.2, MITAD - 0.9, 3.0, pie="Cuatro distribuciones de puntos que se usan")

    # 3 ------------------------------------------------------------------------------------------------
    d.nueva("De dónde se parte", "Y qué le falta a la evaluación de esos trabajos")
    d.puntos([
        ("Vinyals et al. (2015):", "redes de punteros; apuntan a nodos de la entrada para formar secuencias."),
        ("Bello et al. (2016):", "las entrenan con aprendizaje por refuerzo, con el largo de la ruta como recompensa."),
        ("Kool et al. (2019):", "codificador de atención sobre el grafo completo y decodificador autorregresivo. Punto de partida."),
        ("Joshi et al. (2020):", "qué tan bien generalizan a otros tamaños y distribuciones."),
        ("Lo que falta:", "casi siempre se reporta un solo número, el gap medio sobre puntos uniformes de un tamaño."),
    ], tam=20)

    # 4 ------------------------------------------------------------------------------------------------
    d.nueva("Objetivo", "Medir cuánto vale un modelo así, no solo entrenarlo")
    d.puntos([
        ("General:", "entrenar un modelo de atención para TSP y CVRP y evaluarlo con una distribución del gap, no con un número."),
        (1, "Modelo de atención para TSP, CVRP y un costo de distancia y tiempo."),
        (1, "Entrenamiento con REINFORCE solo con puntos uniformes y n ≤ 50."),
        (1, "Gap contra una referencia por instancia: media, mediana, media recortada, RIC, P90, P95 e intervalos bootstrap."),
        (1, "Generalización a n = 100 y 200 y a distribuciones no vistas."),
        (1, "Comparación con líneas base fuertes en calidad y en tiempo."),
    ], tam=20)

    # 5 ------------------------------------------------------------------------------------------------
    d.nueva("El modelo", "Codificador de atención y decodificador autorregresivo")
    d.imagen(IMG / "arquitectura.png", MARGEN, 1.75, ANCHO - 2 * MARGEN, 3.2)
    d.puntos([
        "3 capas de atención multi-cabeza (8 cabezas, 128 dimensiones) sobre todos los puntos; unos 0.7 millones de parámetros.",
        "Cada paso apunta al siguiente nodo con una distribución de probabilidad; los visitados quedan enmascarados.",
        "En el CVRP se enmascaran también los clientes que no caben en la capacidad restante.",
    ], y=5.0, tam=17)

    # 6 ------------------------------------------------------------------------------------------------
    d.nueva("Entrenamiento", "REINFORCE con línea base y currículo de tamaños")
    d.puntos([
        ("Pérdida:", "(costo − línea base) × log-probabilidad; la línea base es la media de 16 rutas muestreadas por instancia."),
        ("Currículo:", "n = 10, 20, 30, 40, 50 (TSP) y 10, 20, 30, 50 (CVRP); instancias nuevas en cada paso."),
        ("Solo uniforme:", "las otras distribuciones y los tamaños 100 y 200 no se ven nunca al entrenar."),
        ("Cómputo:", "una GPU de consumo (RTX 5070 Ti), alrededor de una hora por modelo."),
    ], ancho=MITAD + 0.5, tam=18)
    d.imagen(IMG / "entrenamiento.png", MARGEN + MITAD + 0.7, 1.9, MITAD - 0.7, 3.4, pie="Validación durante el entrenamiento")

    # 7 ------------------------------------------------------------------------------------------------
    d.nueva("Evaluación sin sesgo", "Lo que pide la sección 6 de la propuesta y cómo se cumple")
    d.tabla(MARGEN, 1.75, ["Criterio", "Cómo se cumple"], [
        ["Referencia por instancia", "Exacta (n ≤ 20) o mejor ILS (n mayores)"],
        ["Distribución del gap", "Media, mediana, media recortada, RIC, P90, P95"],
        ["Intervalos de confianza", "Bootstrap de 10 000 remuestreos"],
        ["Muestra grande", "200 a 1 000 instancias por tamaño y distribución"],
        ["Decodificación", "Greedy y mejor de k (16 y 128) por separado"],
        ["Desglose", "Por tamaño y por distribución de puntos"],
        ["Generalización", "Entrena con n ≤ 50; evalúa n = 100 y 200"],
        ["Líneas base fuertes", "Vecino más cercano, 2-opt, Or-opt, ILS, ahorros"],
    ], [3.6, 8.1], tam=14.5, alto_fila=0.52, izq=(0, 1))

    if ref:
        # 8 ----------------------------------------------------------------------------------------------
        d.nueva("¿Qué tan buena es la referencia?", "Sin Concorde ni LKH, la referencia es una ILS: se mide contra el óptimo")
        filas = [[str(x["n"]), str(x["iteraciones"]), x["contra"], f"{x['gap_medio']:.3f} %", f"{x['en_el_optimo']:.0f} %"] for x in ref]
        d.tabla(MARGEN, 1.85, ["n", "Iteraciones", "Se compara con", "Gap medio", "En el óptimo"], filas, [0.9, 1.7, 5.2, 1.9, 2.0], tam=14)
        d.puntos(["La ILS es una cota superior del óptimo: los gaps medidos contra ella son cotas inferiores de los verdaderos."],
                 y=5.9, tam=16)

    return d, (tsp, cvrp, tiempo)


def main():
    d, _ = construir()
    d.guardar(RAIZ / "presentacion" / "presentacion.pdf", RAIZ / "presentacion" / "vista" if "--vista" in sys.argv else None)
    print(f"{len(d.paginas)} diapositivas en presentacion/presentacion.pdf")


if __name__ == "__main__":
    main()
