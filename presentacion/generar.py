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


def minutos(nombre):
    """Duración del entrenamiento, de la última línea de su registro."""
    f = RES / f"entrenamiento_{nombre}.jsonl"
    return round(json.loads(f.read_text(encoding="utf-8").splitlines()[-1])["segundos"] / 60) if f.exists() else "?"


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
        ("Cómputo:", f"una GPU de consumo (RTX 5070 Ti); {minutos('tsp_tiempo')}, {minutos('cvrp')} y {minutos('tsp')} minutos para el modelo de distancia y tiempo, el CVRP y el TSP."),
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

    if tsp:
        _resultados_tsp(d, tsp)
    if cvrp:
        _resultados_cvrp(d, cvrp)
    tsp_o, cvrp_o, tsplib = cargar("tsp_ortools.json"), cargar("cvrp_ortools.json"), cargar("tsplib.json")
    if tsp_o and cvrp_o:
        _ortools(d, tsp_o, cvrp_o)
    if tsplib:
        _tsplib(d, tsplib)
    if tiempo:
        _resultados_tiempo(d, tiempo)
    _cualitativo(d)
    _cierre(d, tsp)
    return d, (tsp, cvrp, tiempo)


GREEDY, K16, K128 = "Modelo (greedy)", "Modelo (mejor de 16)", "Modelo (mejor de 128)"
K128LS, LS, DOSOPT, NN = "Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt", "2-opt", "Vecino más cercano"


def _resultados_tsp(d, tsp):
    m = lambda dist, n, nombre, clave="media": metodo(tsp, dist, n, nombre)[clave]
    ic = lambda dist, n, nombre: metodo(tsp, dist, n, nombre)["ic_media"]

    # 9 --------------------------------------------------------------------------------------------------
    d.nueva("TSP dentro de la distribución de entrenamiento", "n = 50 puntos uniformes, 500 instancias; gap contra la mejor ILS (%)")
    ancho = (ANCHO - 2 * MARGEN - 0.5) / 3
    d.cifra(MARGEN, 1.6, ancho, f"{f2(m('uniforme', 50, GREEDY))} %", f"modelo greedy [{f2(ic('uniforme', 50, GREEDY)[0])}, {f2(ic('uniforme', 50, GREEDY)[1])}]; el 2-opt tiene {f2(m('uniforme', 50, DOSOPT))} %")
    d.cifra(MARGEN + ancho + 0.25, 1.6, ancho, f"{f2(m('uniforme', 50, K16))} %", f"mejor de 16 rutas; el 2-opt con Or-opt tiene {f2(m('uniforme', 50, LS))} %", color=VERDE)
    d.cifra(MARGEN + 2 * (ancho + 0.25), 1.6, ancho, f"{f2(m('uniforme', 50, K128LS))} %",
            f"mejor de 128 + 2-opt + Or-opt; {m('uniforme', 50, K128LS, 'en_el_optimo'):.0f} % de las instancias en la referencia o mejor", color=NARANJA)
    nombres = [NN, DOSOPT, LS, GREEDY, K16, K128, K128LS]
    filas = []
    for nombre in nombres:
        v = metodo(tsp, "uniforme", 50, nombre)
        filas.append([nombre, f"{f2(v['media'])} [{f2(v['ic_media'][0])}, {f2(v['ic_media'][1])}]", f2(v["mediana"]), f2(v["p95"]), f"{v['ms_por_instancia']:.2f}"])
    d.tabla(MARGEN, 3.45, ["Método", "Media [IC 95 %]", "Mediana", "P95", "ms/instancia"], filas, [4.9, 2.6, 1.4, 1.3, 1.8], tam=12.5, alto_fila=0.4, izq=(0,))

    # 10 -------------------------------------------------------------------------------------------------
    d.nueva("Un solo número engaña", "La distribución del gap muestra lo que la media esconde")
    d.imagen(IMG / "distribucion_gap_n50.png", MARGEN, 1.55, 7.7, 4.4, pie="Gap por instancia, n = 50 (caja: cuartiles; bigotes: P5 y P95)")
    g10 = metodo(tsp, "uniforme", 10, GREEDY)
    ga = metodo(tsp, "agrupada", 50, GREEDY)
    d.puntos([
        ("n = 10, greedy:", f"mediana {f2(g10['mediana'])} %, media {f2(g10['media'])} %, P95 {f2(g10['p95'])} %, peor caso {g10['maximo']:.1f} %."),
        ("Agrupadas, n = 50:", f"media {f2(ga['media'])} %, mediana {f2(ga['mediana'])} %, P95 {f2(ga['p95'])} %, peor caso {ga['maximo']:.0f} %."),
        "Casi siempre excelente y en unas pocas instancias se equivoca mucho: el promedio no lo dice.",
    ], x=MARGEN + 8.0, y=1.75, ancho=ANCHO - 2 * MARGEN - 8.0, tam=15.5)

    # 11 -------------------------------------------------------------------------------------------------
    d.nueva("Gap contra el tamaño", "El modelo solo se rinde con n = 100 y 200; con búsqueda local queda parejo")
    d.imagen(IMG / "gap_vs_n.png", MARGEN, 1.55, 7.6, 5.3)
    d.puntos([
        ("n ≤ 50:", "el modelo con mejor de 128 y búsqueda local es el mejor método en las cuatro distribuciones (en n = 10 empata con Or-opt)."),
        ("n = 200 uniforme:", f"el modelo solo tiene {f2(m('uniforme', 200, GREEDY))} % (greedy) y {f2(m('uniforme', 200, K128))} % (mejor de 128); el 2-opt con Or-opt, {f2(m('uniforme', 200, LS))} %."),
        ("Con búsqueda local:", f"{f2(m('uniforme', 200, K128LS))} % contra {f2(m('uniforme', 200, LS))} %: parejo con la heurística clásica."),
    ], x=MARGEN + 7.9, y=1.75, ancho=ANCHO - 2 * MARGEN - 7.9, tam=15)

    # 12 -------------------------------------------------------------------------------------------------
    d.nueva("Greedy contra mejor de k, y calidad contra tiempo", "Fuera de la distribución de entrenamiento, muestrear más rutas empeora")
    d.imagen(IMG / "greedy_vs_k.png", MARGEN, 1.55, 4.6, 3.3, pie="Gap medio, puntos uniformes, por n")
    d.imagen(IMG / "calidad_tiempo.png", MARGEN + 4.9, 1.55, 6.8, 3.3)
    d.puntos([
        f"n = 50: greedy {f2(m('uniforme', 50, GREEDY))} %, k = 16 {f2(m('uniforme', 50, K16))} %, k = 128 {f2(m('uniforme', 50, K128))} %; el modelo con k = 16 supera al 2-opt con Or-opt en menos tiempo ({m('uniforme', 50, K16, 'ms_por_instancia'):.2f} contra {m('uniforme', 50, LS, 'ms_por_instancia'):.2f} ms).",
        f"n = 200: greedy {f2(m('uniforme', 200, GREEDY))} %, k = 16 {f2(m('uniforme', 200, K16))} %, k = 128 {f2(m('uniforme', 200, K128))} %: lo más probable funciona mejor que sacar rutas de una distribución mala.",
    ], y=5.35, tam=15)

    # 13 -------------------------------------------------------------------------------------------------
    d.nueva("Generalización a otros tamaños y distribuciones", "Gap medio (%): el modelo solo se degrada; la búsqueda local lo corrige")
    d.imagen(IMG / "generalizacion.png", MARGEN, 1.5, ANCHO - 2 * MARGEN, 3.6)
    d.puntos([
        f"El modelo solo sube de {f2(m('uniforme', 50, K128))} % (n = 50) a {f2(m('uniforme', 100, K128))} % (n = 100) y {f2(m('uniforme', 200, K128))} % (n = 200); con agrupados, ya {f2(m('agrupada', 50, K128))} % con n = 50.",
        "Con búsqueda local supera al 2-opt con Or-opt hasta n = 100; con n = 200 las diferencias son de décimas de punto: fuera de lo entrenado, el trabajo lo hace la búsqueda local.",
    ], y=5.3, tam=15)


def _resultados_cvrp(d, cvrp):
    m = lambda dist, n, nombre, clave="media": metodo(cvrp, dist, n, nombre)[clave]
    AH, AHRE, K128LSC = "Ahorros", "Ahorros + búsqueda local con reinicios", "Modelo (mejor de 128) + búsqueda local"
    d.nueva("CVRP", "Gap contra la mejor solución conocida entre los métodos")
    d.imagen(IMG / "cvrp_gap.png", MARGEN, 1.5, 6.6, 5.4)
    d.puntos([
        ("n = 20 uniforme:", f"el modelo (mejor de 128) tiene {f2(m('uniforme', 20, K128))} %, cerca de los ahorros ({f2(m('uniforme', 20, AH))} %) y lejos de los ahorros con reinicios ({f2(m('uniforme', 20, AHRE))} %)."),
        ("n = 100 uniforme:", f"modelo {f2(m('uniforme', 100, K128))} % contra ahorros {f2(m('uniforme', 100, AH))} %; con búsqueda local, {f2(m('uniforme', 100, K128LSC))} %, el mejor en tres de las cuatro distribuciones."),
        ("Agrupados, n = 100:", f"greedy {f2(m('agrupada', 100, GREEDY))} %, mejor de 16 {f2(m('agrupada', 100, K16))} %: se degrada y muestrear no ayuda."),
        ("Cuidado:", "la referencia es la mejor solución conocida, incluida la del modelo con búsqueda local, lo que lo favorece."),
    ], x=MARGEN + 6.9, y=1.7, ancho=ANCHO - 2 * MARGEN - 6.9, tam=14.5)


def _promedio(res, n, nombre, clave="media"):
    """Promedio sobre las cuatro distribuciones de una cifra de un método."""
    return sum(metodo(res, dist, n, nombre)[clave] for dist in DISTRIBUCIONES) / len(DISTRIBUCIONES)


def _ortools(d, tsp_o, cvrp_o):
    ORT, LSM, LS2, AHRE, CVLS = "OR-Tools", "Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt", \
        "Ahorros + búsqueda local con reinicios", "Modelo (mejor de 128) + búsqueda local"
    p = lambda res, n, nombre, clave="media": _promedio(res, n, nombre, clave)
    d.nueva("Contra OR-Tools", "Resolvedor de ruteo de Google (búsqueda local guiada) con un límite de tiempo por instancia")
    ns = [20, 50, 100, 200]
    filas = [[etiqueta] + [f2(p(tsp_o, n, nombre)) for n in ns] + [f"{p(tsp_o, 50, nombre, 'ms_por_instancia'):.1f}"]
             for etiqueta, nombre in (("2-opt + Or-opt", LS2), ("Modelo (mejor de 128)", "Modelo (mejor de 128)"),
                                      ("Modelo + 2-opt + Or-opt", LSM), ("OR-Tools (0.5 a 8 s)", ORT))]
    y = d.tabla(MARGEN, 1.6, ["TSP: gap medio (%)", "n = 20", "n = 50", "n = 100", "n = 200", "ms (n = 50)"], filas,
                [3.0, 0.95, 0.95, 0.95, 0.95, 1.4], tam=12, alto_fila=0.45, izq=(0,), negritas=(3,))
    ns2 = [20, 50, 100]
    filas = [[etiqueta] + [f2(p(cvrp_o, n, nombre)) for n in ns2] + [f"{p(cvrp_o, 50, nombre, 'ms_por_instancia'):.1f}"]
             for etiqueta, nombre in (("Ahorros + búsqueda local con reinicios", AHRE), ("Modelo + búsqueda local", CVLS), ("OR-Tools (2 a 10 s)", ORT))]
    y = d.tabla(MARGEN, y + 0.3, ["CVRP: gap medio (%)", "n = 20", "n = 50", "n = 100", "ms (n = 50)"], filas,
                [3.9, 0.95, 0.95, 0.95, 1.4], tam=12, alto_fila=0.45, izq=(0,), negritas=(2,))
    d.puntos([
        f"TSP con n ≤ 20 OR-Tools da el óptimo; con n = 50 queda a {f2(p(tsp_o, 50, ORT))} % contra {f2(p(tsp_o, 50, LSM))} % del modelo con búsqueda local, pero tarda 2 s por instancia y el modelo, {p(tsp_o, 50, LSM, 'ms_por_instancia'):.1f} ms.",
        f"Con n = 100 y 200 sus 4 y 8 s no alcanzan: {f2(p(tsp_o, 100, ORT))} % y {f2(p(tsp_o, 200, ORT))} %, contra {f2(p(tsp_o, 100, LSM))} % y {f2(p(tsp_o, 200, LSM))} % del modelo con búsqueda local.",
        f"CVRP (OR-Tools entra a la referencia): con n = 20 gana OR-Tools ({f2(p(cvrp_o, 20, ORT))} %); con n = 50 y 100 gana por décimas el modelo con búsqueda local.",
    ], x=MARGEN + 8.75, y=1.6, ancho=ANCHO - 2 * MARGEN - 8.75, tam=13)


def _tsplib(d, tsplib):
    """Las 19 instancias de TSPLIB contra su óptimo publicado: gap por método y qué tanta diferencia hay entre ellos."""
    r = tsplib["resumen"]
    media = lambda nombre: r[nombre]["media"]
    seg = lambda nombre: sum(i["metodos"][nombre]["segundos"] for i in tsplib["instancias"]) / len(tsplib["instancias"])
    par = {(c["a"], c["b"]): c for c in tsplib["comparaciones_pareadas"]}
    LSM, LS2, ORT10 = "Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt", "OR-Tools (10 s)"
    d.nueva("Instancias reales: TSPLIB", f"{len(tsplib['instancias'])} instancias de 51 a 200 ciudades, con su óptimo publicado")
    d.imagen(IMG / "tsplib_gap.png", MARGEN, 1.55, 7.4, 5.3)
    p = par[(LSM, LS2)]
    q = par[(ORT10, LSM)]
    d.puntos([
        ("El modelo solo falla:  ", f"{f2(media('Modelo (mejor de 128)'))} % de gap medio (mejor de 128); todas las instancias son más grandes que lo entrenado."),
        ("Con búsqueda local:  ", f"{f2(media(LSM))} % contra {f2(media(LS2))} % del 2-opt con Or-opt; la diferencia pareada ({p['diferencia']:.2f} [{p['ic'][0]:.2f}, {p['ic'][1]:.2f}]) incluye al cero."),
        ("OR-Tools con 10 s:  ", f"{f2(media(ORT10))} % (diferencia {q['diferencia']:.2f} [{q['ic'][0]:.2f}, {q['ic'][1]:.2f}] contra el modelo con búsqueda local), pero {seg(ORT10):.0f} s por instancia contra {seg(LSM):.2f} s."),
        ("La referencia ILS:  ", f"una corrida queda a {f2(media('ILS (una corrida)'))} % del óptimo verdadero: los gaps sintéticos son cotas inferiores, pero cortas."),
    ], x=MARGEN + 7.7, y=1.7, ancho=ANCHO - 2 * MARGEN - 7.7, tam=14)


def _resultados_tiempo(d, tiempo):
    r50 = next(x for x in tiempo if x["n"] == 50)
    fila = lambda metodo_, lam: next(x for x in r50["filas"] if x["metodo"] == metodo_ and x["lambda"] == lam)
    ref0, ref1 = fila("Referencia (ILS)", 0.0), fila("Referencia (ILS)", 1.0)
    mod0, mod1 = fila("Modelo con tiempo (mejor de 128) + 2-opt + Or-opt", 0.0), fila("Modelo con tiempo (mejor de 128) + 2-opt + Or-opt", 1.0)
    dis1, tim1 = fila("Modelo de distancia (ignora el tiempo)", 1.0), fila("Modelo con tiempo (mejor de 128)", 1.0)
    d.nueva("Distancia y tiempo", "Costo (1 − λ)·distancia + λ·tiempo; un solo modelo con λ como entrada")
    d.imagen(IMG / "pareto.png", MARGEN, 1.55, 7.3, 4.6, pie="Distancia y tiempo medios para λ de 0 a 1 (ejes ampliados)")
    d.puntos([
        ("Calidad:", f"con λ = 1 el modelo con tiempo tiene {f2(tim1['media'])} % contra {f2(dis1['media'])} % del modelo de distancia (que ignora el tiempo)."),
        ("Respuesta a λ:", f"de λ = 0 a 1 la referencia pasa de {ref0['distancia_media']:.3f} a {ref1['distancia_media']:.3f} en distancia y de {ref0['tiempo_medio']:.3f} a {ref1['tiempo_medio']:.3f} en tiempo; el modelo, de {mod0['distancia_media']:.3f} a {mod1['distancia_media']:.3f} y de {mod0['tiempo_medio']:.3f} a {mod1['tiempo_medio']:.3f}."),
        ("Frente angosto:", "con una velocidad por punto hay que visitar los mismos puntos y el tiempo es casi proporcional a la distancia. Un frente amplio pide tiempos por calle."),
    ], x=MARGEN + 7.6, y=1.7, ancho=ANCHO - 2 * MARGEN - 7.6, tam=14.5)


def _cualitativo(d):
    r = cargar("rutas_cualitativas.json")
    if not r:
        return
    t_unif, t_agr = r["tsp"]
    cv = {(x["distribucion"], x["metodo"].startswith("Mejor")): x for x in r["cvrp"]}
    d.nueva("Evaluación cualitativa: TSP", "Arriba, una instancia típica; abajo, una agrupada en el percentil 95 del modelo")
    d.imagen(IMG / "rutas_tsp.png", MARGEN, 1.5, 6.9, 5.4)
    d.puntos([
        f"Instancia uniforme (n = 50): las tres rutas coinciden en casi todo; el modelo greedy está a {t_unif['greedy']:.1f} % y con búsqueda local, a {t_unif['ls']:.1f} %.",
        f"Instancia agrupada (n = 100): el modelo greedy cruza varias veces entre grupos con aristas largas, {t_agr['greedy']:.1f} % sobre la referencia.",
        f"Es un fallo de estructura global, no de decisión local; 2-opt y Or-opt quitan los cruces ({t_agr['ls']:.1f} %).",
    ], x=MARGEN + 7.2, y=1.7, ancho=ANCHO - 2 * MARGEN - 7.2, tam=15)
    d.nueva("Evaluación cualitativa: CVRP", "Mejor solución conocida (izquierda) y modelo con mejor de 128 (derecha), n = 50")
    d.imagen(IMG / "rutas_cvrp.png", MARGEN, 1.5, 6.4, 5.4)
    d.puntos([
        f"Ambos usan {cv['uniforme', True]['vehiculos']} vehículos y reparten a los clientes por sectores alrededor del depósito.",
        f"Uniforme: el modelo queda {abs(cv['uniforme', False]['gap']):.1f} % por encima de la mejor conocida; agrupada: {abs(cv['agrupada', False]['gap']):.1f} % por debajo.",
        "Eso recuerda que la referencia es una cota superior: se obtuvo solo con ahorros y búsqueda local.",
    ], x=MARGEN + 6.7, y=1.7, ancho=ANCHO - 2 * MARGEN - 6.7, tam=15)


def _cierre(d, tsp):
    d.nueva("Limitaciones", "Lo que hay que tener presente al leer los resultados")
    d.puntos([
        ("Referencia:", "con n > 20 es una cota superior del óptimo (ILS), así que los gaps son cotas inferiores; se midió su holgura (décimas de punto con n ≥ 100)."),
        ("CVRP:", "la referencia es la mejor solución conocida entre los métodos evaluados."),
        ("Estado del arte:", "se comparó con OR-Tools (con límite de tiempo por instancia) y con TSPLIB, pero no con Concorde ni LKH; las demás líneas base son implementaciones propias por lotes."),
        ("Tiempos:", "mezclan GPU (TSP) y CPU (CVRP); sirven para ordenar los métodos entre sí."),
        ("Velocidades sintéticas:", "el frente de Pareto no dice qué pasaría en las vías de una ciudad."),
        ("Un entrenamiento por modelo:", "una semilla; no se mide la variación entre entrenamientos."),
        ("Ciudad real:", "solo las coordenadas de los cruces de la CDMX, con distancia euclidiana; sin velocidades por calle, tiempos de viaje reales ni multas."),
    ], tam=16.5)

    d.nueva("Conclusiones")
    d.puntos([
        ("Funciona dentro de lo entrenado:", f"con n = 50 uniforme, el modelo con mejor de 128 y búsqueda local queda a {f2(metodo(tsp, 'uniforme', 50, K128LS)['media'])} % contra {f2(metodo(tsp, 'uniforme', 50, LS)['media'])} % del 2-opt con Or-opt." if tsp else "con n = 50."),
        ("Un número engaña:", "la distribución del gap muestra colas largas que la media esconde."),
        ("Generaliza mal:", "a n = 100 y 200 y a puntos agrupados; muestrear más rutas empeora el resultado."),
        ("La búsqueda local lo corrige:", "y entonces el modelo aporta poco; una heurística clásica es más barata y casi igual de buena."),
        ("Distancia y tiempo:", "el modelo responde a λ en el sentido correcto, pero el compromiso con velocidades por punto es chico."),
        ("Contra OR-Tools y TSPLIB:", "el panorama es el mismo; OR-Tools es el más preciso con n ≤ 50, pero tarda segundos contra milisegundos, y en TSPLIB el modelo con búsqueda local no se distingue del 2-opt con Or-opt."),
        ("Lo que sigue:", "comparar con Concorde y LKH; entrenar con n mayor y mezcla de distribuciones; tiempos por calle; varias semillas."),
    ], tam=17.5)

    d.nueva("Referencias")
    refs = [
        "Vinyals, Fortunato y Jaitly (2015). Pointer networks. NeurIPS.",
        "Bello, Pham, Le, Norouzi y Bengio (2016). Neural combinatorial optimization with reinforcement learning.",
        "Kool, van Hoof y Welling (2019). Attention, learn to solve routing problems! ICLR.",
        "Joshi, Cappart, Rousseau y Laurent (2020). Learning TSP requires rethinking generalization.",
        "Vaswani et al. (2017). Attention is all you need. NeurIPS.",
        "Williams (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning.",
        "Kingma y Ba (2014). Adam: a method for stochastic optimization.",
        "Croes (1958). A method for solving traveling-salesman problems.",
        "Clarke y Wright (1964). Scheduling of vehicles from a central depot to a number of delivery points.",
        "Held y Karp (1962). A dynamic programming approach to sequencing problems.",
        "Lourenço, Martin y Stützle (2003). Iterated local search. Handbook of Metaheuristics.",
        "Efron (1979). Bootstrap methods: another look at the jackknife.",
        "Haklay y Weber (2008). OpenStreetMap: user-generated street maps. Datos de OpenStreetMap, licencia ODbL.",
        "Toth y Vigo (2014). Vehicle Routing: Problems, Methods, and Applications.",
        "Reinelt (1991). TSPLIB: a traveling salesman problem library. ORSA Journal on Computing.",
        "Perron y Furnon. OR-Tools. Google. https://developers.google.com/optimization",
        "Voudouris y Tsang (1999). Guided local search and its application to the traveling salesman problem.",
    ]
    d.puntos(refs, tam=12.5, espacio=0.07)


def main():
    d, _ = construir()
    d.guardar(RAIZ / "presentacion" / "presentacion.pdf", RAIZ / "presentacion" / "vista" if "--vista" in sys.argv else None)
    print(f"{len(d.paginas)} diapositivas en presentacion/presentacion.pdf")


if __name__ == "__main__":
    main()
