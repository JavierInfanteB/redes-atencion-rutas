"""Presentación (PDF 16:9, sin código ni capturas de pantalla: solo texto, tablas y gráficas).

    python -m presentacion.generar          # escribe presentacion/presentacion.pdf
    python -m presentacion.generar --vista  # además deja un PNG por diapositiva en presentacion/vista/ (para revisarlas)

Son pocas diapositivas a propósito: de dónde salen los datos, qué modelo se usó y con qué parámetros, cómo se mide y lo
que salió. Las cifras salen de resultados/*.json, igual que las del informe, y las imágenes de presentacion/imagenes/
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
MITAD = (ANCHO - 2 * MARGEN) / 2
GREEDY, K16, K128 = "Modelo (greedy)", "Modelo (mejor de 16)", "Modelo (mejor de 128)"
K128LS, LS, DOSOPT, NN = "Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt", "2-opt", "Vecino más cercano"


def cargar(nombre):
    f = RES / nombre
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _ultima(nombre):
    """Última línea del registro de entrenamiento, o None."""
    f = RES / f"entrenamiento_{nombre}.jsonl"
    return json.loads(f.read_text(encoding="utf-8").splitlines()[-1]) if f.exists() else None


def minutos(nombre):
    """Duración del entrenamiento, de la última línea de su registro."""
    u = _ultima(nombre)
    return round(u["segundos"] / 60) if u else "?"


def pasos(nombre):
    u = _ultima(nombre)
    return f"{u['paso']:,}".replace(",", " ") if u else "?"


def parametros(problema, extra=0):
    """Cantidad de parámetros del modelo, contada sobre el propio código (atencion/modelo.py)."""
    from atencion.modelo import ModeloAtencion
    n = sum(p.numel() for p in ModeloAtencion(problema, extra=extra).parameters())
    return f"{n:,}".replace(",", " ")


def celda(res, dist, n):
    return next(c for c in res["celdas"] if c["distribucion"] == dist and c["n"] == n)


def metodo(res, dist, n, nombre):
    return celda(res, dist, n)["metodos"][nombre]


def f2(x):
    return f"{x:.2f}"


def construir():
    tsp, cvrp, tiempo, ref = cargar("tsp.json"), cargar("cvrp.json"), cargar("tsp_tiempo.json"), cargar("referencia_calidad.json")
    tsp_o, cvrp_o, tsplib = cargar("tsp_ortools.json"), cargar("cvrp_ortools.json"), cargar("tsplib.json")
    d = Diapositivas()

    d.portada(TITULO, "Javier de Jesus Infante Martinez", "Procesamiento del Lenguaje Natural 2026-2 · UNAM, Facultad de Ingeniería",
              "Diciembre de 2026")

    _problema(d)
    _datos(d)
    _modelo(d)
    _entrenamiento(d)
    _medicion(d, ref, tsplib)
    if tsp:
        _tsp_dentro(d, tsp)
        _tsp_fuera(d, tsp)
    if cvrp:
        _resultados_cvrp(d, cvrp)
    if tsp_o and cvrp_o and tsplib:
        _ortools_tsplib(d, tsp_o, cvrp_o, tsplib)
    if tiempo:
        _resultados_tiempo(d, tiempo)
    _cualitativo(d)
    _cierre(d, tsp)
    return d, (tsp, cvrp, tiempo)


# --------------------------------------------------------------------------------------------------------------------
# Qué se hizo, con qué datos y con qué modelo
# --------------------------------------------------------------------------------------------------------------------
def _problema(d):
    d.nueva("El problema y lo que se hizo", "Visitar puntos dispersos con distancia o tiempo mínimos")
    d.puntos([
        ("TSP:", "un vehículo pasa una vez por cada uno de n puntos y vuelve."),
        ("CVRP:", "varios vehículos salen de un depósito y no pueden pasarse de su capacidad."),
        ("Costo:", "distancia, tiempo o una mezcla (1 − λ)·distancia + λ·tiempo."),
        ("Punto de partida:", "Kool, van Hoof y Welling (2019): un codificador de atención sobre el grafo completo y un decodificador "
                              "autorregresivo, entrenado con aprendizaje por refuerzo."),
        ("Lo que falta en esos trabajos:", "casi siempre se reporta un solo número, el gap medio sobre puntos uniformes de un tamaño."),
        ("Lo que se hizo:", "entrenar ese modelo para TSP, CVRP y distancia-tiempo, y medirlo con la distribución completa del gap "
                            "contra una referencia por instancia."),
    ], tam=19)


def _datos(d):
    d.nueva("De dónde salen los datos", "Sintéticos con semilla fija, cruces reales de la CDMX e instancias publicadas")
    d.puntos([
        ("Entrenamiento:", "solo puntos uniformes en el cuadrado unitario, nuevos en cada paso, con n de 10 a 50. En el CVRP, "
                           "demandas enteras de 1 a 9 y capacidad de 20 a 40 según n (como en Kool et al.)."),
        ("Evaluación sintética:", "uniforme, agrupada (3 a 8 grupos gaussianos), densidad variable (30 % de fondo y 3 zonas densas) y "
                                  "ciudad; n = 10, 20, 50, 100 y 200; de 200 a 1 000 instancias por celda en el TSP y de 100 a 500 en el CVRP."),
        ("Ciudad (CDMX):", "5 000 cruces de OpenStreetMap (licencia ODbL): solo sus coordenadas, con distancia euclidiana. "
                           "No hay calles, multas, tiempos de viaje ni velocidades reales."),
        ("Instancias publicadas:", "19 de TSPLIB (51 a 200 ciudades) con su óptimo conocido."),
        ("Velocidades del costo de tiempo:", "sintéticas, 0.35 en el centro y cerca de 1 en la periferia; no son datos de tránsito."),
    ], tam=16, espacio=0.12)
    d.imagen(IMG / "distribuciones.png", MARGEN, 4.95, ANCHO - 2 * MARGEN, 1.75)


def _modelo(d):
    d.nueva("El modelo que se usó", "Codificador de atención y decodificador autorregresivo (Kool et al., 2019)")
    d.imagen(IMG / "arquitectura.png", MARGEN, 1.5, ANCHO - 2 * MARGEN, 2.5)
    d.puntos([
        ("Entrada:", "x e y de cada punto; en el CVRP, también la demanda entre la capacidad."),
        ("Codificador:", "3 capas de atención multi-cabeza sobre todos los puntos: 8 cabezas, 128 dimensiones, capa interna de 512, sin dropout."),
        ("Tres modelos:", "TSP, CVRP y TSP con tiempo (suma la velocidad del punto y λ; un solo modelo sirve para cualquier λ)."),
    ], x=MARGEN, y=4.2, ancho=MITAD - 0.1, tam=14.5, espacio=0.1)
    d.puntos([
        ("Decodificador:", "un paso por nodo: consulta de atención con el grafo, el primer nodo y el actual (en el CVRP, la capacidad restante) "
                           "y logits recortados con 10·tanh. Los visitados, y en el CVRP los que no caben, quedan enmascarados."),
        ("Tamaño:", f"{parametros('tsp')} parámetros en el TSP, {parametros('cvrp')} en el CVRP y {parametros('tsp', 2)} en el TSP con tiempo."),
    ], x=MARGEN + MITAD + 0.2, y=4.2, ancho=MITAD - 0.2, tam=14.5, espacio=0.1)


def _entrenamiento(d):
    d.nueva("Cómo se entrenó", "REINFORCE con línea base y currículo de tamaños")
    d.puntos([
        ("Método:", "REINFORCE; la línea base es la media de K = 16 rutas muestreadas por instancia; lotes de 256 instancias."),
        ("Optimizador:", "Adam con tasa 3·10⁻⁴, calentamiento de 200 pasos y descenso coseno; gradiente recortado a norma 1."),
        ("Currículo de n:", f"TSP 10, 20, 30, 40 y 50 ({pasos('tsp')} pasos); CVRP 10, 20, 30 y 50 ({pasos('cvrp')}); TSP con tiempo 10, 20, 30 y 50 "
                            f"({pasos('tsp_tiempo')}), con λ al azar entre 0 y 1."),
        ("Solo uniforme:", "las otras distribuciones y los tamaños 100 y 200 no se ven nunca al entrenar."),
        ("Cómputo:", f"una GPU de consumo (RTX 5070 Ti): {minutos('tsp')}, {minutos('cvrp')} y {minutos('tsp_tiempo')} minutos para el TSP, el CVRP "
                     "y el TSP con tiempo; una semilla por modelo."),
    ], ancho=MITAD + 0.5, tam=15.5, espacio=0.13)
    d.imagen(IMG / "entrenamiento.png", MARGEN + MITAD + 0.7, 1.9, MITAD - 0.7, 3.4, pie="Validación durante el entrenamiento")


def _medicion(d, ref, tsplib):
    d.nueva("Cómo se mide", "La evaluación sin sesgo que pide la sección 6 de la propuesta")
    y = d.tabla(MARGEN, 1.65, ["Criterio", "Cómo se cumple"], [
        ["Referencia por instancia", "Exacta (n ≤ 20) o mejor ILS (n mayores)"],
        ["Distribución del gap", "Media, mediana, media recortada, RIC, P90, P95"],
        ["Intervalos de confianza", "Bootstrap de 10 000 remuestreos; diferencias pareadas"],
        ["Decodificación", "Greedy y mejor de k (16 y 128) por separado"],
        ["Desglose", "Por tamaño y por distribución de puntos"],
        ["Generalización", "Entrena con n ≤ 50; evalúa n = 100 y 200"],
        ["Líneas base", "Vecino más cercano, 2-opt, Or-opt, ILS, ahorros y OR-Tools"],
    ], [3.6, 8.1], tam=14, alto_fila=0.46, izq=(0, 1))
    textos = []
    if ref:
        g = {n: [x for x in ref if x["n"] == n][-1]["gap_medio"] for n in (50, 100, 200)}
        textos.append(f"Con n > 20 la referencia es una ILS, cota superior del óptimo: contra una ILS más larga queda a {g[50]:.2f} % (n = 50), "
                      f"{g[100]:.2f} % (n = 100) y {g[200]:.2f} % (n = 200)")
    if tsplib:
        textos[-1:] = [(textos[-1] if textos else "") + f"; en TSPLIB, una corrida queda a {tsplib['resumen']['ILS (una corrida)']['media']:.2f} % "
                       "del óptimo publicado. Los gaps medidos son cotas inferiores de los verdaderos."]
    if textos:
        d.puntos(textos, y=y + 0.3, tam=14.5)


# --------------------------------------------------------------------------------------------------------------------
# Resultados
# --------------------------------------------------------------------------------------------------------------------
def _tsp_dentro(d, tsp):
    m = lambda dist, n, nombre, clave="media": metodo(tsp, dist, n, nombre)[clave]
    ic = lambda dist, n, nombre: metodo(tsp, dist, n, nombre)["ic_media"]
    d.nueva("TSP dentro de lo entrenado, y un solo número engaña", "n = 50 puntos uniformes, 500 instancias; gap contra la mejor ILS (%)")
    ancho = (ANCHO - 2 * MARGEN - 0.5) / 3
    d.cifra(MARGEN, 1.55, ancho, f"{f2(m('uniforme', 50, GREEDY))} %", f"modelo greedy [{f2(ic('uniforme', 50, GREEDY)[0])}, {f2(ic('uniforme', 50, GREEDY)[1])}]; el 2-opt tiene {f2(m('uniforme', 50, DOSOPT))} %", alto=1.35)
    d.cifra(MARGEN + ancho + 0.25, 1.55, ancho, f"{f2(m('uniforme', 50, K16))} %", f"mejor de 16 rutas; el 2-opt con Or-opt tiene {f2(m('uniforme', 50, LS))} %", color=VERDE, alto=1.35)
    d.cifra(MARGEN + 2 * (ancho + 0.25), 1.55, ancho, f"{f2(m('uniforme', 50, K128LS))} %",
            f"mejor de 128 + 2-opt + Or-opt; {m('uniforme', 50, K128LS, 'en_el_optimo'):.0f} % de las instancias en la referencia o mejor", color=NARANJA, alto=1.35)
    d.imagen(IMG / "distribucion_gap_n50.png", MARGEN, 3.1, 6.9, 3.6)
    g10 = metodo(tsp, "uniforme", 10, GREEDY)
    ga = metodo(tsp, "agrupada", 50, GREEDY)
    d.puntos([
        ("Gap por instancia, n = 50:", "caja de cuartiles y bigotes de P5 a P95."),
        ("n = 10, greedy:", f"mediana {f2(g10['mediana'])} %, media {f2(g10['media'])} %, P95 {f2(g10['p95'])} %, peor caso {g10['maximo']:.1f} %."),
        ("Agrupadas, n = 50:", f"media {f2(ga['media'])} %, mediana {f2(ga['mediana'])} %, peor caso {ga['maximo']:.0f} %."),
        "Casi siempre excelente y en unas pocas instancias se equivoca mucho: el promedio no lo dice.",
    ], x=MARGEN + 7.2, y=3.2, ancho=ANCHO - 2 * MARGEN - 7.2, tam=13.5, espacio=0.1)


def _tsp_fuera(d, tsp):
    m = lambda dist, n, nombre, clave="media": metodo(tsp, dist, n, nombre)[clave]
    d.nueva("TSP fuera de lo entrenado", "El modelo solo se degrada; con búsqueda local queda parejo con la heurística clásica")
    d.imagen(IMG / "gap_vs_n.png", MARGEN, 1.55, 7.2, 5.3)
    d.puntos([
        ("Solo el modelo:", f"con puntos uniformes pasa de {f2(m('uniforme', 50, K128))} % (n = 50) a {f2(m('uniforme', 100, K128))} % (n = 100) y "
                            f"{f2(m('uniforme', 200, K128))} % (n = 200); agrupados, ya {f2(m('agrupada', 50, K128))} % con n = 50."),
        ("Más rutas empeoran:", f"con n = 200, greedy {f2(m('uniforme', 200, GREEDY))} % y mejor de 128 {f2(m('uniforme', 200, K128))} %."),
        ("Con búsqueda local:", f"{f2(m('uniforme', 200, K128LS))} % contra {f2(m('uniforme', 200, LS))} % del 2-opt con Or-opt: "
                                "fuera de lo entrenado, el trabajo lo hace la búsqueda local."),
    ], x=MARGEN + 7.5, y=1.7, ancho=ANCHO - 2 * MARGEN - 7.5, tam=14, espacio=0.14)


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


def _ortools_tsplib(d, tsp_o, cvrp_o, tsplib):
    """OR-Tools y las instancias reales de TSPLIB, en una sola diapositiva."""
    ORT, AHRE, CVLS = "OR-Tools", "Ahorros + búsqueda local con reinicios", "Modelo (mejor de 128) + búsqueda local"
    r = tsplib["resumen"]
    seg = lambda nombre: sum(i["metodos"][nombre]["segundos"] for i in tsplib["instancias"]) / len(tsplib["instancias"])
    par = {(c["a"], c["b"]): c for c in tsplib["comparaciones_pareadas"]}
    tsp = lambda n, nombre: f2(_promedio(tsp_o, n, nombre))
    cv = lambda nombre: f2(_promedio(cvrp_o, 50, nombre))
    d.nueva("Contra OR-Tools y en instancias reales (TSPLIB)", "Gap medio (%); OR-Tools es el resolvedor de ruteo de Google, con un límite de tiempo por instancia")
    filas = [
        ["Heurística clásica *", tsp(50, LS), tsp(200, LS), cv(AHRE), f2(r[LS]["media"]), f"{seg(LS):.2f}"],
        ["Modelo (mejor de 128) + búsqueda local", tsp(50, K128LS), tsp(200, K128LS), cv(CVLS), f2(r[K128LS]["media"]), f"{seg(K128LS):.2f}"],
        ["Modelo solo (mejor de 128)", tsp(50, K128), tsp(200, K128), "", f2(r[K128]["media"]), f"{seg(K128):.2f}"],
        ["OR-Tools", tsp(50, ORT), tsp(200, ORT), cv(ORT), f2(r["OR-Tools (10 s)"]["media"]), f"{seg('OR-Tools (10 s)'):.2f}"],
    ]
    y = d.tabla(MARGEN, 1.65, ["Método", "TSP n = 50", "TSP n = 200", "CVRP n = 50", "TSPLIB", "s por inst. (TSPLIB)"], filas,
                [4.1, 1.35, 1.45, 1.45, 1.15, 2.2], tam=13, alto_fila=0.47, izq=(0,), negritas=(3,))
    d.texto(MARGEN, y + 0.08, "* 2-opt + Or-opt en el TSP y en TSPLIB; ahorros con búsqueda local y reinicios en el CVRP. TSP y CVRP: promedio de las "
                              "cuatro distribuciones (OR-Tools con 0.5 a 10 s por instancia); TSPLIB: 19 instancias con n de 51 a 200.", tam=10.5, color=GRIS,
            ancho=ANCHO - 2 * MARGEN)
    p = par[(K128LS, LS)]
    d.puntos([
        ("OR-Tools:", f"el más preciso con TSP n ≤ 50 y CVRP n = 20, pero tarda segundos por instancia (10 s en TSPLIB) contra {seg(K128LS):.2f} s del modelo con búsqueda local; "
                      f"con n = 100 y 200 queda parejo con él ({tsp(100, ORT)} % y {tsp(200, ORT)} % contra {tsp(100, K128LS)} % y {tsp(200, K128LS)} %)."),
        ("TSPLIB:", f"el modelo solo falla ({f2(r[K128]['media'])} %; todas las instancias son más grandes que lo entrenado) y con búsqueda local no se distingue del 2-opt con Or-opt "
                    f"(diferencia pareada {p['diferencia']:.2f} [{p['ic'][0]:.2f}, {p['ic'][1]:.2f}], incluye al cero)."),
    ], y=y + 0.85, tam=15, espacio=0.14)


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
    d.nueva("Evaluación cualitativa", "TSP: una instancia típica y una agrupada difícil. CVRP con n = 50: mejor conocida y modelo")
    d.imagen(IMG / "rutas_tsp.png", MARGEN, 1.45, 6.2, 4.1)
    d.imagen(IMG / "rutas_cvrp.png", MARGEN + 6.5, 1.45, ANCHO - 2 * MARGEN - 6.5, 4.1)
    d.puntos([
        f"TSP uniforme (n = 50): las tres rutas casi coinciden; el modelo greedy está a {t_unif['greedy']:.1f} % y con búsqueda local, a {t_unif['ls']:.1f} %.",
        f"TSP agrupado (n = 100): el modelo greedy cruza varias veces entre grupos, {t_agr['greedy']:.1f} % sobre la referencia; 2-opt y Or-opt quitan los cruces ({t_agr['ls']:.1f} %).",
        f"CVRP: ambos usan {cv['uniforme', True]['vehiculos']} vehículos y reparten por sectores; el modelo queda {abs(cv['uniforme', False]['gap']):.1f} % por encima en la uniforme y {abs(cv['agrupada', False]['gap']):.1f} % por debajo en la agrupada (la referencia es una cota superior).",
    ], y=5.7, tam=12.5, espacio=0.07)


def _cierre(d, tsp):
    d.nueva("Conclusiones y limitaciones")
    x2 = MARGEN + MITAD + 0.25
    d.texto(MARGEN, 1.3, "Lo que se encontró", tam=17, peso="bold", color=AZUL_CLARO)
    d.puntos([
        ("Dentro de lo entrenado funciona:", f"n = 50 uniforme, el modelo con mejor de 128 y búsqueda local queda a {f2(metodo(tsp, 'uniforme', 50, K128LS)['media'])} % contra {f2(metodo(tsp, 'uniforme', 50, LS)['media'])} % del 2-opt con Or-opt." if tsp else "con n = 50."),
        ("Un número engaña:", "la distribución del gap muestra colas largas que la media esconde."),
        ("Fuera de lo entrenado generaliza mal:", "n = 100 y 200 y puntos agrupados; muestrear más rutas empeora."),
        ("La búsqueda local lo corrige,", "y entonces el modelo aporta poco; lo mismo en TSPLIB y contra OR-Tools (más preciso con n ≤ 50, pero segundos contra milisegundos)."),
        ("Distancia y tiempo:", "el modelo responde a λ, pero con velocidades por punto el compromiso es chico."),
    ], x=MARGEN, y=1.8, ancho=MITAD + 0.1, tam=13.5, espacio=0.1)
    d.texto(x2, 1.3, "Limitaciones", tam=17, peso="bold", color=AZUL_CLARO)
    d.puntos([
        ("Referencia:", "con n > 20 es una cota superior del óptimo (ILS), así que los gaps son cotas inferiores; en el CVRP es la mejor solución conocida entre los métodos."),
        ("Sin Concorde ni LKH;", "OR-Tools con límite de tiempo por instancia."),
        ("Ciudad real:", "solo coordenadas de cruces; sin velocidades por calle, tiempos de viaje reales ni multas."),
        ("Velocidades sintéticas;", "una semilla por modelo; los tiempos mezclan GPU (TSP) y CPU (CVRP)."),
    ], x=x2, y=1.8, ancho=MITAD - 0.25, tam=13.5, espacio=0.1)
    d.texto(MARGEN, 6.15, "Lo que sigue: comparar con Concorde y LKH; entrenar con n mayor y mezcla de distribuciones; tiempos por calle; varias semillas.",
            tam=13.5, color=GRIS, ancho=ANCHO - 2 * MARGEN)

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
