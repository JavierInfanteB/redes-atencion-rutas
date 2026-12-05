"""Mini motor de diapositivas 16:9 sobre matplotlib: título, tarjetas, viñetas, imágenes, cifras y tablas. Sin código en
las diapositivas. Cada diapositiva es una figura; el PDF queda con el texto como texto y se puede guardar una copia PNG de
cada una para revisarla a ojo. El contenido se arma en generar.py; aquí solo está el diseño.

Diseño: fondo blanco, un azul tinta para los títulos, los tres colores de las gráficas (azul, verde y naranja) como
acentos, tarjetas con sombra suave y un motivo de ruta (puntos unidos por una línea) en la portada y en cada título.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

ANCHO, ALTO = 13.333, 7.5                                   # pulgadas
MARGEN = 0.8
AZUL, AZUL_CLARO, TEXTO, GRIS = "#0F2A43", "#0072B2", "#1D2B3A", "#6B7C8F"       # tinta, acento, texto, gris
VERDE, NARANJA, FONDO_SUAVE = "#009E73", "#D55E00", "#EEF4FA"
LINEA, SOMBRA = "#D5E1EC", "#E3EBF3"

try:
    font_manager.findfont("Segoe UI", fallback_to_default=False)
    FUENTE = "Segoe UI"
except ValueError:
    FUENTE = "DejaVu Sans"
plt.rcParams.update({"font.family": FUENTE, "pdf.fonttype": 42, "figure.max_open_warning": 0})


class Diapositivas:
    def __init__(self, pie="UNAM, FI · Procesamiento del Lenguaje Natural 2026-2"):
        self.pie = pie
        self.paginas = []
        medidor = plt.figure(figsize=(ANCHO, ALTO), dpi=100)
        self._render = medidor.canvas.get_renderer()
        self._medidor = medidor

    # -- medición y texto ----------------------------------------------------------------------------------
    def _ancho(self, texto, tam, peso="normal"):
        prop = font_manager.FontProperties(family=FUENTE, size=tam, weight=peso)
        return self._render.get_text_width_height_descent(texto, prop, ismath=False)[0] / 100.0

    def envolver(self, texto, tam, ancho, peso="normal", primera=0.0):
        """Parte el texto en líneas que caben en `ancho` pulgadas (la primera con `primera` pulgadas ya ocupadas)."""
        lineas, actual, libre = [], "", ancho - primera
        for palabra in [w for w in texto.replace(" %", " %").split(" ") if w]:      # el % no se separa de su número
            prueba = (actual + " " + palabra).strip()
            if self._ancho(prueba, tam, peso) <= libre or not actual:
                actual = prueba
            else:
                lineas.append(actual)
                actual, libre = palabra, ancho
        if actual:
            lineas.append(actual)
        return lineas

    def texto(self, x, y, s, tam=18, peso="normal", color=TEXTO, ancho=None, alinear="left", estilo="normal", interlinea=1.32):
        """Texto en (x, y) = esquina superior izquierda; con `ancho` lo parte en líneas. Devuelve la y donde termina."""
        lineas = self.envolver(s, tam, ancho, peso) if ancho else [s]
        paso = tam * interlinea / 72
        for i, linea in enumerate(lineas):
            self.ax.text(x, y + i * paso, linea, fontsize=tam, fontweight=peso, color=color, va="top", ha=alinear, fontstyle=estilo, zorder=4)
        return y + len(lineas) * paso

    # -- formas ----------------------------------------------------------------------------------------------
    def _caja(self, x, y, ancho, alto, fondo="white", borde=LINEA, sombra=True, radio=0.14):
        """Rectángulo redondeado con sombra suave (debajo de todo lo que se dibuje encima)."""
        if sombra:
            self.ax.add_patch(FancyBboxPatch((x + 0.04, y + 0.06), ancho, alto, boxstyle=f"round,pad=0,rounding_size={radio}",
                                             facecolor=SOMBRA, edgecolor="none", zorder=0.6))
        self.ax.add_patch(FancyBboxPatch((x, y), ancho, alto, boxstyle=f"round,pad=0,rounding_size={radio}",
                                         facecolor=fondo, edgecolor=borde, lw=1.0, zorder=1))

    def _ruta(self, puntos, color, nodo="white", grosor=1.6, radio=0.07, z=2, alfa=1.0):
        """Puntos unidos por una línea: el motivo de rutas."""
        p = np.asarray(puntos)
        self.ax.plot(p[:, 0], p[:, 1], color=color, lw=grosor, alpha=alfa, zorder=z, solid_capstyle="round", solid_joinstyle="round")
        for x, y in p:
            self.ax.add_patch(Circle((x, y), radio, facecolor=nodo, edgecolor=color, lw=1.2, alpha=alfa, zorder=z + 0.1))

    # -- estructura ----------------------------------------------------------------------------------------
    def _pagina(self, fondo="white"):
        fig = plt.figure(figsize=(ANCHO, ALTO), facecolor=fondo)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, ANCHO)
        ax.set_ylim(ALTO, 0)
        ax.axis("off")
        self.fig, self.ax = fig, ax
        self.paginas.append(fig)

    def nueva(self, titulo, subtitulo=None, seccion=None):
        self._pagina()
        if seccion:
            self.texto(MARGEN, 0.26, seccion.upper(), tam=10.5, peso="bold", color=AZUL_CLARO)
        self.texto(MARGEN, 0.5, titulo, tam=27, peso="bold", color=AZUL)
        if subtitulo:
            self.texto(MARGEN, 1.08, subtitulo, tam=15, color=GRIS)
        # motivo de ruta en la esquina, tenue
        x0 = ANCHO - MARGEN - 1.9
        self._ruta([(x0, 0.62), (x0 + 0.45, 0.28), (x0 + 0.95, 0.66), (x0 + 1.4, 0.34), (x0 + 1.9, 0.6)], "#BCD3E8", radio=0.055, grosor=1.3)
        self.ax.plot([MARGEN, ANCHO - MARGEN], [ALTO - 0.58, ALTO - 0.58], color=LINEA, lw=0.9, zorder=1)
        self.texto(MARGEN, ALTO - 0.46, self.pie, tam=9, color=GRIS)
        self.texto(ANCHO - MARGEN, ALTO - 0.46, str(len(self.paginas)), tam=10, peso="bold", color=AZUL_CLARO, alinear="right")

    def portada(self, titulo, autor, curso, fecha):
        self._pagina(fondo=AZUL)
        rng = np.random.default_rng(11)
        pts = np.column_stack([7.4 + 5.1 * rng.random(26), 0.7 + 6.1 * rng.random(26)])
        orden, resto = [0], list(range(1, len(pts)))                      # ruta del vecino más cercano sobre los puntos
        while resto:
            j = min(resto, key=lambda k: np.hypot(*(pts[k] - pts[orden[-1]])))
            orden.append(j)
            resto.remove(j)
        r = pts[orden + [0]]
        self.ax.plot(r[:, 0], r[:, 1], color="#4DA3DC", lw=1.7, alpha=0.75, zorder=2, solid_joinstyle="round")
        for i, (x, y) in enumerate(pts[orden]):
            color = NARANJA if i == 0 else ("#38D0A6" if i % 5 == 0 else "white")
            self.ax.add_patch(Circle((x, y), 0.14 if i == 0 else 0.075, facecolor=color, edgecolor="none", zorder=3, alpha=1 if i == 0 else 0.92))
        self.ax.add_patch(Rectangle((MARGEN, 1.05), 0.9, 0.07, color=NARANJA, lw=0))
        self.texto(MARGEN, 1.4, titulo, tam=27, peso="bold", color="white", ancho=6.2, interlinea=1.22)
        self.texto(MARGEN, ALTO - 2.35, autor, tam=20, peso="bold", color="white")
        self.texto(MARGEN, ALTO - 1.8, curso, tam=14, color="#BFD7EA", ancho=6.0)
        self.texto(MARGEN, ALTO - 0.95, fecha, tam=13, color="#8FB4D3")

    # -- contenido -----------------------------------------------------------------------------------------
    def puntos(self, lista, x=MARGEN, y=1.75, ancho=ANCHO - 2 * MARGEN, tam=20, espacio=0.16):
        """Viñetas. Cada elemento es un texto, (nivel, texto) o (nivel, negrita, texto): la negrita va al inicio."""
        for item in lista:
            if isinstance(item, str):
                nivel, negrita, resto = 0, None, item
            elif len(item) == 2:
                nivel, negrita, resto = (item[0], None, item[1]) if isinstance(item[0], int) else (0, item[0], item[1])
            else:
                nivel, negrita, resto = item
            t = tam - 2.5 * nivel
            sangria, bx = 0.3, x + 0.4 * nivel
            self.ax.add_patch(Circle((bx + 0.07, y + t * 0.62 / 72), 0.04, facecolor=AZUL_CLARO if nivel == 0 else GRIS, edgecolor="none", zorder=4))
            ancho_linea = ancho - sangria - 0.4 * nivel
            primera = self._ancho(negrita, t, "bold") * 1.05 + 0.3 * t / 72 if negrita else 0.0     # + un espacio (la medición lo recorta y subestima la negrita)
            lineas = self.envolver(resto, t, ancho_linea, primera=primera)
            if negrita:
                self.ax.text(bx + sangria, y, negrita, fontsize=t, fontweight="bold", color=AZUL, va="top", zorder=4)
            paso = t * 1.32 / 72
            for i, linea in enumerate(lineas):
                self.ax.text(bx + sangria + (primera if i == 0 else 0), y + i * paso, linea, fontsize=t, color=TEXTO if nivel == 0 else "#444444", va="top", zorder=4)
            y += len(lineas) * paso + espacio
        return y

    def tarjeta(self, x, y, ancho, alto, titulo, cuerpo, color=AZUL_CLARO, tam=13, tam_titulo=15.5):
        """Tarjeta con un punto de color y un título; el cuerpo es un texto o una lista de viñetas (ver `puntos`)."""
        self._caja(x, y, ancho, alto)
        self.ax.add_patch(Circle((x + 0.3, y + 0.31), 0.075, facecolor=color, edgecolor="none", zorder=4))
        self.texto(x + 0.5, y + 0.17, titulo, tam=tam_titulo, peso="bold", color=AZUL)
        if isinstance(cuerpo, str):
            return self.texto(x + 0.3, y + 0.66, cuerpo, tam=tam, ancho=ancho - 0.6)
        return self.puntos(cuerpo, x=x + 0.3, y=y + 0.66, ancho=ancho - 0.55, tam=tam, espacio=0.07)

    def imagen(self, ruta, x, y, ancho_max, alto_max, pie=None, marco=True):
        """Imagen ajustada al recuadro sin deformarla y centrada, sobre una tarjeta blanca y con un pie opcional.
        Devuelve (ancho, alto) usados."""
        img = mpimg.imread(str(ruta))
        h, w = img.shape[:2]
        escala = min(ancho_max / w, alto_max / h)
        ww, hh = w * escala, h * escala
        px, py = x + (ancho_max - ww) / 2, y + (alto_max - hh) / 2
        if marco:
            self._caja(px - 0.1, py - 0.1, ww + 0.2, hh + 0.2, radio=0.1)
        self.ax.imshow(img, extent=(px, px + ww, py + hh, py), aspect="auto", interpolation="lanczos", zorder=2)
        if pie:
            self.texto(x + ancho_max / 2, py + hh + 0.16, pie, tam=11, color=GRIS, ancho=ancho_max, alinear="center", estilo="italic")
        self.ax.set_xlim(0, ANCHO)
        self.ax.set_ylim(ALTO, 0)
        return ww, hh

    def cifra(self, x, y, ancho, numero, descripcion, color=AZUL_CLARO, alto=1.5, tam_num=30, tam_desc=12.5):
        """Tarjeta con un número grande de color y una explicación corta."""
        self._caja(x, y, ancho, alto)
        self.ax.add_patch(Rectangle((x + 0.2, y + 0.14), 0.5, 0.05, color=color, lw=0, zorder=4))
        self.texto(x + 0.2, y + 0.3, numero, tam=tam_num, peso="bold", color=color)
        self.texto(x + 0.2, y + 0.3 + tam_num * 1.32 / 72 + 0.06, descripcion, tam=tam_desc, ancho=ancho - 0.4, color=TEXTO)

    def cifra_linea(self, x, y, ancho, alto, numero, etiqueta, color=AZUL_CLARO, tam_num=17, tam_desc=11.5):
        """Tarjeta baja con el número y su etiqueta en una sola línea."""
        self._caja(x, y, ancho, alto, radio=0.1)
        self.ax.add_patch(Rectangle((x + 0.18, y + 0.15), 0.06, alto - 0.3, color=color, lw=0, zorder=4))
        self.ax.text(x + 0.38, y + alto / 2, numero, fontsize=tam_num, fontweight="bold", color=color, va="center", zorder=4)
        self.ax.text(x + 0.38 + self._ancho(numero, tam_num, "bold") * 1.05 + 0.18, y + alto / 2, etiqueta, fontsize=tam_desc, color=TEXTO, va="center", zorder=4)

    def tabla(self, x, y, columnas, filas, anchos, tam=14, negritas=(), alto_fila=0.46, izq=(0,)):
        """Tabla: encabezado en azul tinta y filas con un filete; `negritas` son índices de filas de datos a resaltar."""
        cx = x
        self.ax.add_patch(Rectangle((x, y), sum(anchos), alto_fila, color=AZUL, lw=0, zorder=1))
        for j, (c, a) in enumerate(zip(columnas, anchos)):
            self.ax.text(cx + (0.12 if j in izq else a / 2), y + alto_fila / 2, c, fontsize=tam, fontweight="bold", color="white",
                         va="center", ha="left" if j in izq else "center", zorder=4)
            cx += a
        for i, fila in enumerate(filas):
            yy = y + alto_fila * (i + 1)
            resaltada = i in negritas
            self.ax.add_patch(Rectangle((x, yy), sum(anchos), alto_fila, color="#E3F0FA" if resaltada else ("#F5F9FD" if i % 2 == 0 else "white"), lw=0, zorder=1))
            self.ax.plot([x, x + sum(anchos)], [yy + alto_fila, yy + alto_fila], color=LINEA, lw=0.8, zorder=1.5)
            if resaltada:
                self.ax.add_patch(Rectangle((x, yy), 0.07, alto_fila, color=AZUL_CLARO, lw=0, zorder=2))
            cx = x
            for j, (c, a) in enumerate(zip(fila, anchos)):
                self.ax.text(cx + (0.12 if j in izq else a / 2), yy + alto_fila / 2, str(c), fontsize=tam, color=TEXTO, va="center",
                             ha="left" if j in izq else "center", fontweight="bold" if resaltada else "normal", zorder=4)
                cx += a
        return y + alto_fila * (len(filas) + 1)

    # -- salida --------------------------------------------------------------------------------------------
    def guardar(self, pdf, carpeta_png=None):
        pdf = Path(pdf)
        pdf.parent.mkdir(parents=True, exist_ok=True)
        with PdfPages(pdf) as salida:
            for i, fig in enumerate(self.paginas, 1):
                salida.savefig(fig, facecolor=fig.get_facecolor())
                if carpeta_png:
                    Path(carpeta_png).mkdir(parents=True, exist_ok=True)
                    fig.savefig(Path(carpeta_png) / f"{i:02d}.png", dpi=110, facecolor=fig.get_facecolor())
        for fig in self.paginas + [self._medidor]:
            plt.close(fig)
