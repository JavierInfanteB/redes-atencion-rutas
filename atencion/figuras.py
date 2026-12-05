"""Figuras (PDF vectorial) y tablas (.tex) del informe, a partir de resultados/*.json, *.npz y *.jsonl.

    python -m atencion.figuras             # escribe informe/figuras/*.pdf e informe/tablas/*.tex
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import estadistica

RAIZ = Path(__file__).resolve().parent.parent
RES, FIG, TAB = RAIZ / "resultados", RAIZ / "informe" / "figuras", RAIZ / "informe" / "tablas"
SUFIJO = ""                      # "_rapido" para probar con la evaluación chica
DISTRIBUCIONES = ("uniforme", "agrupada", "variable", "ciudad")
ETIQUETA = {"uniforme": "Uniforme", "agrupada": "Agrupada", "variable": "Densidad variable", "ciudad": "Ciudad (CDMX)"}
# paleta de Okabe e Ito (legible con daltonismo); las líneas base van punteadas y el modelo lleno
ESTILO = {
    "Vecino más cercano": ("#7f7f7f", "--", "v"), "2-opt": ("#E69F00", "--", "s"), "Or-opt": ("#CC79A7", "--", "^"),
    "2-opt + Or-opt": ("#D55E00", "--", "D"), "Modelo (greedy)": ("#56B4E9", "-", "o"),
    "Modelo (mejor de 16)": ("#0072B2", "-", "o"), "Modelo (mejor de 128)": ("#009E73", "-", "o"),
    "Modelo (mejor de 128) + 2-opt + Or-opt": ("#000000", "-", "*"),
    "Ahorros": ("#E69F00", "--", "s"), "Ahorros + búsqueda local con reinicios": ("#882255", "--", "P"), "Ahorros + búsqueda local": ("#D55E00", "--", "D"),
    "Modelo (mejor de 128) + búsqueda local": ("#000000", "-", "*"),
    "OR-Tools": ("#332288", "--", "X"), "OR-Tools (1 s)": ("#88CCEE", "--", "X"), "OR-Tools (10 s)": ("#332288", "--", "X"),
    "ILS (una corrida)": ("#999933", "--", "P"),
}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "legend.fontsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 150,
                     "savefig.bbox": "tight", "pdf.fonttype": 42})


def _cargar(nombre):
    f = RES / nombre
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def _estilo(nombre):
    return ESTILO.get(nombre, ("#444444", "-", "o"))


def _celda(res, dist, n):
    return next((c for c in res["celdas"] if c["distribucion"] == dist and c["n"] == n), None)


def _tamanos(res):
    return sorted({c["n"] for c in res["celdas"]})


def _plano(*ejes):
    """Marcas de los ejes logarítmicos como números (0.1, 1, 10) y no como potencias."""
    from matplotlib.ticker import FuncFormatter
    for ax in ejes:
        for eje, escala in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if escala == "log":
                eje.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                eje.set_minor_formatter(FuncFormatter(lambda v, _: ""))


def _guardar(fig, nombre):
    _plano(*fig.axes)
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / nombre)
    # copias PNG: las de la presentación (la prueba rápida las deja aparte, fuera del repositorio)
    vista = RAIZ / "informe" / "prueba" / "png" if SUFIJO else RAIZ / "presentacion" / "imagenes"
    vista.mkdir(parents=True, exist_ok=True)
    fig.savefig(vista / nombre.replace(".pdf", ".png"), dpi=130 if SUFIJO else 220)
    plt.close(fig)


def _leyenda_abajo(fig, ax, ncol=4):
    h, l = ax.get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=ncol, frameon=False, bbox_to_anchor=(0.5, -0.02 - 0.045 * (len(l) // ncol)))


def _lineas_de_etapas(ax, filas):
    previo = None
    for f in filas:
        if previo is not None and f["n"] != previo["n"]:
            ax.axvline(previo["paso"], color="#999999", lw=0.6, ls=":")
            ax.text(previo["paso"], ax.get_ylim()[1], f' n={f["n"]}', va="top", ha="left", fontsize=6, color="#555555")
        previo = f


def entrenamiento():
    tsp = [json.loads(x) for x in (RES / "entrenamiento_tsp.jsonl").read_text(encoding="utf-8").splitlines()] if (RES / "entrenamiento_tsp.jsonl").exists() else None
    cvrp = [json.loads(x) for x in (RES / "entrenamiento_cvrp.jsonl").read_text(encoding="utf-8").splitlines()] if (RES / "entrenamiento_cvrp.jsonl").exists() else None
    if not (tsp and cvrp):
        return
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.4))
    ax[0].plot([f["paso"] for f in tsp], [f["gap_val"] for f in tsp], color="#0072B2", marker="o", ms=2.5, lw=1)
    ax[0].set(xlabel="Paso de entrenamiento", ylabel="Gap medio en validación (%)", title="TSP (greedy, contra la referencia)")
    ax[0].set_yscale("log")
    ax[1].plot([f["paso"] for f in cvrp], [f["largo_val"] for f in cvrp], color="#D55E00", marker="o", ms=2.5, lw=1)
    ax[1].set(xlabel="Paso de entrenamiento", ylabel="Recorrido medio en validación", title="CVRP (greedy)")
    for a, filas in zip(ax, (tsp, cvrp)):
        a.figure.canvas.draw()
        _lineas_de_etapas(a, filas)
    fig.tight_layout()
    _guardar(fig, "entrenamiento.pdf")


def gap_vs_n(res, nombre="gap_vs_n.pdf", metodos=None):
    metodos = metodos or ["Vecino más cercano", "2-opt", "2-opt + Or-opt", "Modelo (greedy)", "Modelo (mejor de 16)",
                          "Modelo (mejor de 128)", "Modelo (mejor de 128) + 2-opt + Or-opt"]
    ns = _tamanos(res)
    fig, ejes = plt.subplots(2, 2, figsize=(6.3, 4.6), sharex=True, sharey=True)
    for ax, dist in zip(ejes.ravel(), DISTRIBUCIONES):
        for m in metodos:
            xs, ys, lo, hi = [], [], [], []
            for n in ns:
                c = _celda(res, dist, n)
                if c and m in c["metodos"]:
                    v = c["metodos"][m]
                    xs.append(n), ys.append(v["media"]), lo.append(v["media"] - v["ic_media"][0]), hi.append(v["ic_media"][1] - v["media"])
            col, ls, mk = _estilo(m)
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, ls=ls, marker=mk, ms=3.5, lw=1, capsize=1.5, label=m)
        ax.set(title=ETIQUETA[dist], xscale="log", yscale="log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
    for ax in ejes[1]:
        ax.set_xlabel("Número de puntos n")
    for ax in ejes[:, 0]:
        ax.set_ylabel("Gap medio (%)")
    fig.tight_layout()
    _leyenda_abajo(fig, ejes[0, 0], ncol=3)
    _guardar(fig, nombre)


def distribucion_gap(res, n, nombre):
    crudos = np.load(RES / f"tsp{SUFIJO}_gaps.npz")
    metodos = ["2-opt", "2-opt + Or-opt", "Modelo (greedy)", "Modelo (mejor de 128)", "Modelo (mejor de 128) + 2-opt + Or-opt"]
    fig, ejes = plt.subplots(1, 4, figsize=(6.3, 2.7), sharey=True)
    for ax, dist in zip(ejes, DISTRIBUCIONES):
        datos = [crudos[f"{dist}|{n}|{m}"] for m in metodos]
        caja = ax.boxplot(datos, whis=(5, 95), showfliers=False, patch_artist=True, widths=0.65,
                          medianprops={"color": "black", "lw": 1})
        for parche, m in zip(caja["boxes"], metodos):
            parche.set(facecolor=_estilo(m)[0], alpha=0.75, lw=0.6)
        ax.set(title=ETIQUETA[dist], yscale="symlog", yticks=[-1, 0, 1, 3, 10, 30, 100], ylim=(-1.5, 120))
        ax.set_yticklabels(["-1", "0", "1", "3", "10", "30", "100"])
        ax.set_xticks([])
    ejes[0].set_ylabel("Gap por instancia (%)")
    fig.tight_layout()
    asas = [plt.Rectangle((0, 0), 1, 1, fc=_estilo(m)[0], alpha=0.75) for m in metodos]
    fig.legend(asas, metodos, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
    _guardar(fig, nombre)


def calidad_tiempo(res, nombre="calidad_tiempo.pdf"):
    ns = [n for n in (50, 200) if n in _tamanos(res)]
    if not ns:
        return
    fig, ejes = plt.subplots(1, len(ns), figsize=(6.3, 2.8), squeeze=False)
    for ax, n in zip(ejes[0], ns):
        c = _celda(res, "uniforme", n)
        for m, v in c["metodos"].items():
            col, _, mk = _estilo(m)
            ax.scatter(v["ms_por_instancia"], v["media"], color=col, marker=mk, s=28, zorder=3, label=m)
        ax.set(xscale="log", yscale="log", xlabel="Milisegundos por instancia (lote en la GPU)", title=f"n = {n}, uniforme")
    ejes[0, 0].set_ylabel("Gap medio (%)")
    fig.tight_layout()
    _leyenda_abajo(fig, ejes[0, 0], ncol=2)
    _guardar(fig, nombre)


def mapa_de_calor(res, nombre="generalizacion.pdf", metodos=("2-opt + Or-opt", "Modelo (mejor de 128)", "Modelo (mejor de 128) + 2-opt + Or-opt")):
    ns = _tamanos(res)
    fig, ejes = plt.subplots(1, len(metodos), figsize=(6.3, 2.2), sharey=True)
    todo = [res_[m]["media"] for c in res["celdas"] for res_ in [c["metodos"]] for m in metodos if m in res_]
    vmax = max(todo)
    for ax, m in zip(ejes, metodos):
        z = np.array([[(_celda(res, d, n) or {"metodos": {m: {"media": np.nan}}})["metodos"][m]["media"] for n in ns] for d in DISTRIBUCIONES])
        im = ax.imshow(z, cmap="YlOrBr", vmin=0, vmax=vmax, aspect="auto")
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                ax.text(j, i, f"{z[i, j]:.1f}", ha="center", va="center", fontsize=7, color="white" if z[i, j] > 0.6 * vmax else "black")
        ax.set_xticks(range(len(ns)), [str(n) for n in ns])
        ax.set_title(m.replace(" + 2-opt + Or-opt", "\n+ 2-opt + Or-opt").replace("Modelo (mejor de 128)", "Modelo (mejor de 128)"), fontsize=7)
        ax.set_xlabel("n")
        ax.grid(False)
    ejes[0].set_yticks(range(4), [ETIQUETA[d] for d in DISTRIBUCIONES])
    fig.tight_layout()
    fig.colorbar(im, ax=ejes, shrink=0.8, label="Gap medio (%)", pad=0.02)
    _guardar(fig, nombre)


def greedy_vs_k(res, nombre="greedy_vs_k.pdf"):
    ks = [("Modelo (greedy)", 1), ("Modelo (mejor de 16)", 16), ("Modelo (mejor de 128)", 128)]
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for n, col in zip(_tamanos(res), ["#0072B2", "#009E73", "#E69F00", "#D55E00", "#CC79A7"]):
        c = _celda(res, "uniforme", n)
        ys = [c["metodos"][m]["media"] for m, _ in ks]
        ax.plot([k for _, k in ks], ys, marker="o", ms=3.5, lw=1, color=col, label=f"n = {n}")
    ax.set(xscale="log", yscale="log", xlabel="Rutas muestreadas k (1 = greedy)", ylabel="Gap medio (%)", xticks=[1, 16, 128])
    ax.set_xticklabels(["1", "16", "128"])
    ax.minorticks_off()
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    _guardar(fig, nombre)


def cvrp_figura(res, nombre="cvrp_gap.pdf"):
    metodos = ["Vecino más cercano", "Ahorros", "Ahorros + búsqueda local", "Ahorros + búsqueda local con reinicios",
               "Modelo (greedy)", "Modelo (mejor de 16)", "Modelo (mejor de 128)", "Modelo (mejor de 128) + búsqueda local"]
    ns = _tamanos(res)
    fig, ejes = plt.subplots(2, 2, figsize=(6.3, 4.4), sharex=True, sharey=True)
    for ax, dist in zip(ejes.ravel(), DISTRIBUCIONES):
        for m in metodos:
            ys = [_celda(res, dist, n)["metodos"][m] for n in ns]
            col, ls, mk = _estilo(m)
            ax.errorbar(ns, [y["media"] for y in ys], yerr=[[y["media"] - y["ic_media"][0] for y in ys], [y["ic_media"][1] - y["media"] for y in ys]],
                        color=col, ls=ls, marker=mk, ms=3.5, lw=1, capsize=1.5, label=m)
        ax.set(title=ETIQUETA[dist], xscale="log", yscale="log")
        ax.set_xticks(ns, [str(n) for n in ns])
        ax.minorticks_off()
    for ax in ejes[1]:
        ax.set_xlabel("Número de clientes n")
    for ax in ejes[:, 0]:
        ax.set_ylabel("Gap medio (%)")
    fig.tight_layout()
    _leyenda_abajo(fig, ejes[0, 0], ncol=3)
    _guardar(fig, nombre)


def pareto(tiempo, nombre="pareto.pdf"):
    """Distancia media y tiempo medio de cada método para λ de 0 a 1 (n = 50 y 100). Los ejes están ampliados: con una
    velocidad por nodo el frente es angosto, porque hay que pasar por todos los puntos."""
    if not tiempo:
        return
    rs = [x for x in tiempo if x["n"] in (50, 100)] or tiempo[-1:]
    fig, ejes = plt.subplots(1, len(rs), figsize=(6.3, 3.2), squeeze=False)
    series = {"Referencia (ILS)": ("#000000", "-", "*", "Referencia (ILS)"),
              "Modelo con tiempo (mejor de 128) + 2-opt + Or-opt": ("#009E73", "-", "o", "Modelo con tiempo (mejor de 128) + 2-opt + Or-opt"),
              "Modelo con tiempo (mejor de 128)": ("#0072B2", "-", "^", "Modelo con tiempo (mejor de 128)"),
              "Modelo de distancia (ignora el tiempo)": ("#D55E00", "--", "s", "Modelo de distancia (ignora el tiempo)"),
              "2-opt + Or-opt": ("#E69F00", "--", "D", "2-opt + Or-opt")}
    for ax, r in zip(ejes[0], rs):
        for m, (col, ls, mk, etiqueta) in series.items():
            f = sorted((x for x in r["filas"] if x["metodo"] == m), key=lambda x: x["lambda"])
            if not f:
                continue
            xs, ys = [x["distancia_media"] for x in f], [x["tiempo_medio"] for x in f]
            ax.plot(xs, ys, color=col, ls=ls, marker=mk, ms=4, lw=0.9, label=etiqueta)
            if m in ("Referencia (ILS)", "Modelo con tiempo (mejor de 128) + 2-opt + Or-opt"):
                for k, (x, y) in ((0, (xs[0], ys[0])), (-1, (xs[-1], ys[-1]))):
                    ax.annotate(f"λ={f[k]['lambda']:g}", (x, y), textcoords="offset points",
                                xytext=(-4 if k == 0 else 4, 5 if m == "Referencia (ILS)" else -9), fontsize=6,
                                ha="right" if k == 0 else "left", color=col)
        ax.set(xlabel="Distancia media del recorrido", title=f"n = {r['n']}")
        ax.margins(0.12)
    ejes[0, 0].set_ylabel("Tiempo medio de viaje")
    manijas, etiquetas = ejes[0, 0].get_legend_handles_labels()
    fig.tight_layout()
    fig.legend(manijas, etiquetas, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.17), fontsize=7)
    _guardar(fig, nombre)


def distribuciones():
    """Una instancia de n = 100 de cada distribución, para mostrar cómo se ven los datos."""
    from . import datos
    fig, ejes = plt.subplots(1, 4, figsize=(6.3, 1.9))
    for ax, dist in zip(ejes, DISTRIBUCIONES):
        p = datos.puntos(dist, 100, 1, 11)[0].numpy()
        ax.scatter(p[:, 0], p[:, 1], s=5, color="#0072B2")
        ax.set(title=ETIQUETA[dist], xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), aspect="equal", xticks=[], yticks=[])
        ax.grid(False)
    fig.tight_layout()
    _guardar(fig, "distribuciones.pdf")


def velocidades():
    """Campo de velocidades sintético del costo de tiempo: lento al centro, rápido en la periferia."""
    import torch
    from .tiempo import velocidad
    g = torch.linspace(0, 1, 120)
    xy = torch.stack(torch.meshgrid(g, g, indexing="xy"), -1).reshape(1, -1, 2)
    v = velocidad(xy).reshape(120, 120).numpy()
    fig, ax = plt.subplots(figsize=(3.2, 2.7))
    im = ax.imshow(v, extent=(0, 1, 0, 1), origin="lower", cmap="YlGnBu", vmin=0.3, vmax=1.0)
    ax.set(xticks=[], yticks=[], title="Velocidad relativa")
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    _guardar(fig, "velocidades.pdf")


def arquitectura():
    """Esquema del modelo: codificador de atención y decodificador autorregresivo."""
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
    fig, ax = plt.subplots(figsize=(6.3, 2.5))
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def caja(x, y, w, h, texto, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=color, ec="#333333", lw=0.8))
        ax.text(x + w / 2, y + h / 2, texto, ha="center", va="center", fontsize=7)

    def flecha(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=8, lw=0.9, color="#333333"))

    caja(1, 14, 15, 12, "Puntos\n(x, y)\n(+ demanda)", "#E8F1F8")
    caja(22, 11, 26, 18, "Codificador\n3 capas de atención\nmulti-cabeza (8)\nsobre todo el grafo", "#CFE3F2")
    caja(55, 22, 20, 12, "Contexto\ngrafo, primero,\nactual (capacidad)", "#FCEFD5")
    caja(55, 4, 20, 12, "Atención sobre\nlos nodos no\nvisitados (máscara)", "#D6EFE6")
    caja(81, 13, 17, 14, "Siguiente\nnodo\n(softmax, C=10)", "#F7DDD0")
    flecha(16, 20, 22, 20)
    flecha(48, 22, 55, 27)
    flecha(48, 18, 55, 11)
    flecha(65, 22, 65, 16)
    flecha(75, 10, 81, 16)
    flecha(75, 28, 81, 24)
    ax.annotate("", xy=(55, 31), xytext=(90, 27), arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", connectionstyle="arc3,rad=0.35"))
    ax.text(72, 37.5, "el nodo elegido pasa a ser el actual", fontsize=6.5, ha="center", color="#333333")
    _guardar(fig, "arquitectura.pdf")


def tsplib_figura(res, nombre="tsplib_gap.pdf"):
    """Gap contra el óptimo publicado en cada instancia de TSPLIB (ordenadas por tamaño)."""
    metodos = ["2-opt + Or-opt", "Modelo (greedy)", "Modelo (mejor de 128)", "Modelo (mejor de 128) + 2-opt + Or-opt",
               "ILS (una corrida)", "OR-Tools (10 s)"]
    filas = res["instancias"]
    fig, ax = plt.subplots(figsize=(6.3, 2.9))
    for m in metodos:
        col, ls, mk = _estilo(m)
        ax.plot(range(len(filas)), [f["metodos"][m]["gap"] for f in filas], color=col, ls=ls, marker=mk, ms=3.5, lw=0.7, label=m)
    ax.set(ylabel="Gap contra el óptimo publicado (%)", yscale="symlog", ylim=(0, None), xlim=(-0.6, len(filas) - 0.4))
    ax.set_yticks([0, 1, 2, 5, 10, 20, 50, 100], ["0", "1", "2", "5", "10", "20", "50", "100"])
    ax.set_xticks(range(len(filas)), [f"{f['nombre']}\n{f['n']}" for f in filas], rotation=90, fontsize=6)
    fig.tight_layout()
    _leyenda_abajo(fig, ax, ncol=3)
    _guardar(fig, nombre)


# ---------------------------------------------------------------- tablas ----

def _f(x, d=2):
    return f"{x:.{d}f}".replace("-", "$-$")           # signo menos tipográfico (en modo texto, "-" saldría como guion)


def _escribir(nombre, texto):
    TAB.mkdir(parents=True, exist_ok=True)
    (TAB / nombre).write_text(texto, encoding="utf-8")


def tabla_estadisticas(res, dist, n, nombre):
    c = _celda(res, dist, n)
    if not c:
        return
    filas = [r"\begin{tabular}{lrrrrrrr}", r"\toprule",
             r"Método & Media [IC 95\,\%] & Mediana & Recortada & RIC & P90 & P95 & ms \\", r"\midrule"]
    for m, v in c["metodos"].items():
        filas.append(f"{m} & {_f(v['media'])} [{_f(v['ic_media'][0])}, {_f(v['ic_media'][1])}] & {_f(v['mediana'])} & {_f(v['media_recortada'])} & "
                     f"{_f(v['iqr'])} & {_f(v['p90'])} & {_f(v['p95'])} & {_f(v['ms_por_instancia'], 2)} \\\\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_generalizacion(res, nombre):
    ns = _tamanos(res)
    m_a, m_b = "Modelo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt"
    filas = [r"\begin{tabular}{l" + "c" * len(ns) + "}", r"\toprule",
             "Distribución & " + " & ".join(f"$n={n}$" for n in ns) + r" \\", r"\midrule"]
    for d in DISTRIBUCIONES:
        celdas = []
        for n in ns:
            c = _celda(res, d, n)
            va, vb = c["metodos"][m_a], c["metodos"][m_b]
            celdas.append(f"{_f(va['media'])} / {_f(vb['media'])}")           # modelo con búsqueda local / 2-opt con Or-opt
        filas.append(ETIQUETA[d] + " & " + " & ".join(celdas) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_referencia(r, nombre):
    if not r:
        return
    filas = [r"\begin{tabular}{rrlrrr}", r"\toprule", r"$n$ & Iteraciones & Se compara con & Gap medio (\%) & En el óptimo (\%) & Máximo (\%) \\", r"\midrule"]
    for x in r:
        filas.append(f"{x['n']} & {x['iteraciones']} & {x['contra']} & {_f(x['gap_medio'], 3)} & {_f(x['en_el_optimo'], 1)} & {_f(x['maximo'], 2)} \\\\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_pareada(res, nombre, ns=(50, 200), solo=None):
    """Diferencia de gap medio (modelo menos línea base, sobre las mismas instancias) con su IC al 95 %.
    `solo`: lista de pares (a, b) para dejar solo esas comparaciones (y con los nombres completos de los métodos)."""
    filas = [r"\begin{tabular}{llllr}", r"\toprule",
             rf"$n$ & Distribución & {'Modelo' if solo is None else 'Método'} & Frente a & Diferencia [IC 95\,\%] \\", r"\midrule"]
    for n in ns:
        for x in res["comparaciones_pareadas"]:
            if x["n"] == n and (solo is None or (x["a"], x["b"]) in solo):
                filas.append(f"{n} & {ETIQUETA[x['distribucion']]} & {x['a'].replace('Modelo ', '') if solo is None else x['a']} & {x['b']} & "
                             f"{_f(x['diferencia'])} [{_f(x['ic'][0])}, {_f(x['ic'][1])}] \\\\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_cvrp(res, nombre):
    ns = _tamanos(res)
    metodos = list(res["celdas"][0]["metodos"])
    filas = [r"\begin{tabular}{l" + "r" * (len(ns) * 2) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{$n={n}$}}" for n in ns) + r" \\",
             "Método & " + " & ".join("Media & P95" for _ in ns) + r" \\", r"\midrule"]
    for m in metodos:
        celdas = []
        for n in ns:
            vs = [_celda(res, d, n)["metodos"][m] for d in DISTRIBUCIONES]
            celdas += [_f(np.mean([v["media"] for v in vs])), _f(np.mean([v["p95"] for v in vs]))]
        filas.append(m + " & " + " & ".join(celdas) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_tsplib(res, nombre):
    """Una fila por instancia (gap contra el óptimo publicado) y al final la media, la mediana y el máximo."""
    metodos = ["2-opt + Or-opt", "Modelo (greedy)", "Modelo (mejor de 128)", "Modelo (mejor de 128) + 2-opt + Or-opt",
               "ILS (una corrida)", "OR-Tools (10 s)"]
    cabecera = ["2-opt + Or-opt", r"Modelo \emph{greedy}", "Modelo ($k=128$)", "Modelo + búsqueda local", "ILS (una corrida)", "OR-Tools (10 s)"]
    filas = [r"\begin{tabular}{lrr" + "r" * len(metodos) + "}", r"\toprule", "Instancia & $n$ & Óptimo & " + " & ".join(cabecera) + r" \\", r"\midrule"]
    for f in res["instancias"]:
        filas.append(f"{f['nombre']} & {f['n']} & {f['optimo']} & " + " & ".join(_f(f["metodos"][m]["gap"]) for m in metodos) + r" \\")
    filas.append(r"\midrule")
    for etiqueta, clave in (("Media", "media"), ("Mediana", "mediana"), ("Máximo", "maximo")):
        filas.append(f"{etiqueta} & & & " + " & ".join(_f(res["resumen"][m][clave]) for m in metodos) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


def tabla_tiempo(tiempo, nombre):
    if not tiempo:
        return
    r = next((x for x in tiempo if x["n"] == 50), tiempo[-1])
    lambdas = sorted({x["lambda"] for x in r["filas"]})
    metodos = [m for m in dict.fromkeys(x["metodo"] for x in r["filas"]) if m != "Referencia (ILS)"]
    filas = [r"\begin{tabular}{l" + "r" * len(lambdas) + "}", r"\toprule", "Método & " + " & ".join(rf"$\lambda={l:g}$" for l in lambdas) + r" \\", r"\midrule"]
    for m in metodos:
        por = {x["lambda"]: x for x in r["filas"] if x["metodo"] == m}
        filas.append(m + " & " + " & ".join(_f(por[l]["media"]) for l in lambdas) + r" \\")
    filas += [r"\bottomrule", r"\end{tabular}"]
    _escribir(nombre, "\n".join(filas))


# --------------------------------------------------------- números del texto ----

CODIGO = {"Vecino más cercano": "nn", "2-opt": "dosopt", "Or-opt": "oropt", "2-opt + Or-opt": "ls", "Modelo (greedy)": "greedy",
          "Modelo (mejor de 16)": "k16", "Modelo (mejor de 128)": "k128", "Modelo (mejor de 128) + 2-opt + Or-opt": "k128ls",
          "Ahorros": "ah", "Ahorros + búsqueda local": "ahls", "Ahorros + búsqueda local con reinicios": "ahre",
          "Modelo (mejor de 128) + búsqueda local": "k128ls", "Modelo de distancia (ignora el tiempo)": "dist",
          "Modelo con tiempo (greedy)": "greedy", "Modelo con tiempo (mejor de 128)": "k128",
          "Modelo con tiempo (mejor de 128) + 2-opt + Or-opt": "k128ls", "Referencia (ILS)": "ref",
          "OR-Tools": "ort", "OR-Tools (1 s)": "ort1", "OR-Tools (10 s)": "ort10", "ILS (una corrida)": "ils1", "ILS (mejor de 32)": "ils32"}


def _estadisticas(v):
    s = {"media": _f(v["media"]), "icmin": _f(v["ic_media"][0]), "icmax": _f(v["ic_media"][1]), "mediana": _f(v["mediana"]),
         "recortada": _f(v["media_recortada"]), "iqr": _f(v["iqr"]), "p90": _f(v["p90"]), "p95": _f(v["p95"]), "max": _f(v["maximo"], 1),
         "optimo": _f(v["en_el_optimo"], 0), "neg": _f(v.get("gap_negativo", 0), 0)}
    if "ms_por_instancia" in v:
        s["ms"] = _f(v["ms_por_instancia"], 2) if v["ms_por_instancia"] >= 0.1 else _f(v["ms_por_instancia"], 3)
    return s


def numeros_tsplib(res, d):
    """Cifras de la evaluación con TSPLIB: por método (tsplib-ort10-media), por instancia (tsplib-eil51-ort10) y pareadas."""
    d["tsplib-instancias"] = str(len(res["instancias"]))
    for m, v in res["resumen"].items():
        for k, x in _estadisticas(v).items():
            d[f"tsplib-{CODIGO[m]}-{k}"] = x
        d[f"tsplib-{CODIGO[m]}-seg"] = _f(v["segundos_medios"], 3 if v["segundos_medios"] < 0.1 else 2)
    for f in res["instancias"]:
        for m, v in f["metodos"].items():
            d[f"tsplib-{f['nombre']}-{CODIGO[m]}"] = _f(v["gap"])
        d[f"tsplib-{f['nombre']}-n"], d[f"tsplib-{f['nombre']}-optimo"] = str(f["n"]), str(f["optimo"])
    d["tsplib-ils-peor-corrida"] = _f(max(max(f["ils_gaps_corridas"]) for f in res["instancias"]))
    for x in res["comparaciones_pareadas"]:
        k = f"par-tsplib-{CODIGO[x['a']]}-{CODIGO[x['b']]}"
        d[k + "-dif"], d[k + "-icmin"], d[k + "-icmax"] = _f(x["diferencia"]), _f(x["ic"][0]), _f(x["ic"][1])
    d["tsplib-modelo-mejor-que-ls"] = str(sum(f["metodos"]["Modelo (mejor de 128) + 2-opt + Or-opt"]["gap"] < f["metodos"]["2-opt + Or-opt"]["gap"] for f in res["instancias"]))
    d["tsplib-ort10-mejor-que-modelo"] = str(sum(f["metodos"]["OR-Tools (10 s)"]["gap"] < f["metodos"]["Modelo (mejor de 128) + 2-opt + Or-opt"]["gap"] for f in res["instancias"]))


def numeros(tsp, cvrp, tiempo, tsp_o=None, cvrp_o=None, tsplib=None):
    """informe/numeros.tex: una macro por cifra que el texto cita, para que el texto y las tablas salgan de los mismos datos.
    En el texto: \num{tsp-uniforme-50-ls-media}. Las evaluaciones con OR-Tools (menos instancias por celda) usan el prefijo
    tspo y cvrpo, y la de TSPLIB, tsplib."""
    d = {}
    if tsplib:
        numeros_tsplib(tsplib, d)
    for nombre, res in (("tsp", tsp), ("cvrp", cvrp), ("tspo", tsp_o), ("cvrpo", cvrp_o)):
        if not res:
            continue
        for c in res["celdas"]:
            d[f"{nombre}-{c['distribucion']}-{c['n']}-instancias"] = str(c["instancias"])
            d[f"{nombre}-{c['distribucion']}-{c['n']}-largoref"] = _f(c["largo_referencia_medio"], 3)
            for m, v in c["metodos"].items():
                for k, x in _estadisticas(v).items():
                    d[f"{nombre}-{c['distribucion']}-{c['n']}-{CODIGO[m]}-{k}"] = x
        for n in _tamanos(res):
            for m in res["celdas"][0]["metodos"]:
                vs = [_celda(res, dd, n)["metodos"][m] for dd in DISTRIBUCIONES]
                for k in ("media", "p95", "mediana"):
                    d[f"{nombre}-prom-{n}-{CODIGO[m]}-{k}"] = _f(np.mean([v[k] for v in vs]))
                d[f"{nombre}-prom-{n}-{CODIGO[m]}-ms"] = _f(np.mean([v["ms_por_instancia"] for v in vs]), 2)
        for x in res["comparaciones_pareadas"]:
            k = f"par-{nombre}-{x['distribucion']}-{x['n']}-{CODIGO[x['a']]}-{CODIGO[x['b']]}"
            d[k + "-dif"], d[k + "-icmin"], d[k + "-icmax"] = _f(x["diferencia"]), _f(x["ic"][0]), _f(x["ic"][1])
    for nombre in ("tsp", "cvrp", "tsp_tiempo"):
        arch = RES / f"entrenamiento_{nombre}.jsonl"
        if arch.exists():
            filas = [json.loads(x) for x in arch.read_text(encoding="utf-8").splitlines()]
            k = nombre.replace("_", "-")
            d[f"entren-{k}-pasos"], d[f"entren-{k}-min"] = str(filas[-1]["paso"]), _f(filas[-1]["segundos"] / 60, 0)
            for kk in ("gap_val", "largo_val", "costo_val_lambda_0.5"):
                if kk in filas[-1]:                     # la primera que exista: el TSP trae gap_val y largo_val
                    d[f"entren-{k}-final"] = _f(filas[-1][kk], 2)
                    break
            if "largo_val" in filas[-1]:
                d[f"entren-{k}-largo"] = _f(filas[-1]["largo_val"], 2)
            clave = next((kk for kk in ("gap_val", "largo_val", "costo_val_lambda_0.5") if kk in filas[-1]), None)
            for n in sorted({f["n"] for f in filas}):                       # primer y último valor de validación de cada etapa
                etapa = [f[clave] for f in filas if f["n"] == n]
                d[f"entren-{k}-n{n}-primero"], d[f"entren-{k}-n{n}-ultimo"] = _f(etapa[0], 2), _f(etapa[-1], 2)
    rutas = _cargar("rutas_cualitativas.json") or {"tsp": [], "cvrp": []}
    for k, x in enumerate(rutas["tsp"]):
        d[f"rutas-tsp-{k}-greedy"], d[f"rutas-tsp-{k}-ls"] = _f(x["greedy"], 1), _f(x["ls"], 1)
    for x in rutas["cvrp"]:
        met = "ref" if x["metodo"].startswith("Mejor") else "modelo"
        d[f"rutas-cvrp-{x['distribucion']}-{met}-vehiculos"], d[f"rutas-cvrp-{x['distribucion']}-{met}-gap"] = str(x["vehiculos"]), _f(abs(x["gap"]), 1)
    for x in (_cargar("referencia_calidad.json") or []):
        pref = f"ref-{x['n']}-{'exacto' if 'exacto' in x['contra'] else 'ils'}-{x['iteraciones']}"
        d[pref + "-gap"], d[pref + "-optimo"], d[pref + "-max"] = _f(x["gap_medio"], 3), _f(x["en_el_optimo"], 0), _f(x["maximo"], 2)
    crudos = RES / f"tsp_tiempo{SUFIJO}_gaps.npz"
    pares = (("Modelo con tiempo (mejor de 128)", "Modelo de distancia (ignora el tiempo)", "k128-dist"),
             ("Modelo con tiempo (mejor de 128) + 2-opt + Or-opt", "2-opt + Or-opt", "k128ls-ls"))
    for r in (tiempo or []):
        if crudos.exists():                                   # diferencias pareadas del costo entre el modelo con tiempo y las líneas base
            z = np.load(crudos)
            for lam in sorted({x["lambda"] for x in r["filas"]}):
                for a_, b_, cod in pares:
                    ka, kb = f"{r['n']}|{lam}|{a_}", f"{r['n']}|{lam}|{b_}"
                    if ka in z.files and kb in z.files:
                        q = estadistica.diferencia_pareada(z[ka], z[kb])
                        pref = f"tiempo-par-{r['n']}-{f'{lam:g}'.replace('.', '')}-{cod}"
                        d[pref + "-dif"], d[pref + "-icmin"], d[pref + "-icmax"] = _f(q["diferencia"]), _f(q["ic"][0]), _f(q["ic"][1])
        for x in r["filas"]:
            lam = f"{x['lambda']:g}".replace(".", "")
            k = f"tiempo-{r['n']}-{lam}-{CODIGO[x['metodo']]}"
            d[k + "-dist"], d[k + "-tmp"] = _f(x["distancia_media"], 3), _f(x["tiempo_medio"], 3)
            if "media" in x:
                d[k + "-media"], d[k + "-p95"] = _f(x["media"]), _f(x["p95"])
    lineas = ["% generado por atencion/figuras.py; no editar a mano", r"\providecommand{\num}[1]{\csname num@#1\endcsname}"]
    for k in sorted(d):
        lineas.append(r"\expandafter\def\csname num@" + k + r"\endcsname{" + d[k] + "}")
    (RAIZ / "informe" / ("prueba" if SUFIJO else "") / "numeros.tex").write_text("\n".join(lineas) + "\n", encoding="utf-8")


def main():
    tsp, cvrp, tiempo = _cargar(f"tsp{SUFIJO}.json"), _cargar(f"cvrp{SUFIJO}.json"), _cargar(f"tsp_tiempo{SUFIJO}.json")
    tsp_o, cvrp_o, tsplib = _cargar(f"tsp_ortools{SUFIJO}.json"), _cargar(f"cvrp_ortools{SUFIJO}.json"), _cargar(f"tsplib{SUFIJO}.json")
    entrenamiento()
    distribuciones()
    arquitectura()
    velocidades()
    if tsp:
        gap_vs_n(tsp)
        for n in (20, 50, 100, 200):
            if n in _tamanos(tsp):
                distribucion_gap(tsp, n, f"distribucion_gap_n{n}.pdf")
                tabla_estadisticas(tsp, "uniforme", n, f"estadisticas_n{n}.tex")
        if 50 in _tamanos(tsp):
            tabla_estadisticas(tsp, "agrupada", 50, "estadisticas_agrupada_n50.tex")
        calidad_tiempo(tsp)
        mapa_de_calor(tsp)
        greedy_vs_k(tsp)
        tabla_generalizacion(tsp, "generalizacion.tex")
        tabla_pareada(tsp, "pareada.tex", [n for n in (50, 200) if n in _tamanos(tsp)])
    if cvrp:
        cvrp_figura(cvrp)
        tabla_cvrp(cvrp, "cvrp.tex")
        tabla_pareada(cvrp, "pareada_cvrp.tex", [n for n in (50,) if n in _tamanos(cvrp)])
    if tsp_o:
        tabla_cvrp(tsp_o, "tsp_ortools.tex")                 # la misma tabla (media y P95 promediados sobre las distribuciones)
        tabla_pareada(tsp_o, "pareada_tsp_ortools.tex", [n for n in (50, 100, 200) if n in _tamanos(tsp_o)], solo=[("Modelo (mejor de 128) + 2-opt + Or-opt", "OR-Tools")])
    if cvrp_o:
        tabla_cvrp(cvrp_o, "cvrp_ortools.tex")
        tabla_pareada(cvrp_o, "pareada_cvrp_ortools.tex", [n for n in (50,) if n in _tamanos(cvrp_o)],
                      solo=[("Modelo (mejor de 128) + búsqueda local", "OR-Tools"), ("OR-Tools", "Ahorros + búsqueda local con reinicios")])
    if tsplib:
        tsplib_figura(tsplib)
        tabla_tsplib(tsplib, "tsplib.tex")
    tabla_referencia(_cargar("referencia_calidad.json"), "referencia.tex")
    pareto(tiempo)
    tabla_tiempo(tiempo, "tiempo.tex")
    numeros(tsp, cvrp, tiempo, tsp_o, cvrp_o, tsplib)


if __name__ == "__main__":
    import sys
    if "--rapido" in sys.argv:
        SUFIJO, FIG, TAB = "_rapido", RAIZ / "informe" / "prueba" / "figuras", RAIZ / "informe" / "prueba" / "tablas"
    main()
