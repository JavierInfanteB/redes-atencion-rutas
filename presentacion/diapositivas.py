"""Mini motor de diapositivas 16:9 sobre matplotlib: título, viñetas, imágenes, cifras y tablas. Sin código en las
diapositivas. Cada diapositiva es una figura; el PDF queda con el texto como texto y se puede guardar una copia PNG de
cada una para revisarla a ojo. El contenido se arma en generar.py; aquí solo está el diseño.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

ANCHO, ALTO = 13.333, 7.5                                   # pulgadas
MARGEN = 0.8
AZUL, AZUL_CLARO, TEXTO, GRIS = "#0B3C5D", "#0072B2", "#222222", "#6E6E6E"
VERDE, NARANJA, FONDO_SUAVE = "#009E73", "#D55E00", "#F4F8FB"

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
            self.ax.text(x, y + i * paso, linea, fontsize=tam, fontweight=peso, color=color, va="top", ha=alinear, fontstyle=estilo)
        return y + len(lineas) * paso

    # -- estructura ----------------------------------------------------------------------------------------
    def _pagina(self, fondo="white"):
        fig = plt.figure(figsize=(ANCHO, ALTO), facecolor=fondo)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, ANCHO)
        ax.set_ylim(ALTO, 0)
        ax.axis("off")
        self.fig, self.ax = fig, ax
        self.paginas.append(fig)

    def nueva(self, titulo, subtitulo=None):
        self._pagina()
        self.ax.add_patch(Rectangle((0, 0), 0.16, ALTO, color=AZUL_CLARO, lw=0))
        self.texto(MARGEN, 0.42, titulo, tam=29, peso="bold", color=AZUL)
        if subtitulo:
            self.texto(MARGEN, 1.08, subtitulo, tam=16, color=GRIS)
        self.texto(MARGEN, ALTO - 0.42, self.pie, tam=9, color=GRIS)
        self.texto(ANCHO - MARGEN, ALTO - 0.42, str(len(self.paginas)), tam=9, color=GRIS, alinear="right")

    def portada(self, titulo, autor, curso, fecha):
        self._pagina(fondo=AZUL)
        self.ax.add_patch(Rectangle((0, ALTO - 1.05), ANCHO, 1.05, color=AZUL_CLARO, lw=0))
        self.texto(MARGEN + 0.25, 1.25, titulo, tam=36, peso="bold", color="white", ancho=ANCHO - 2 * MARGEN - 0.5, interlinea=1.22)
        self.texto(MARGEN + 0.25, ALTO - 2.7, autor, tam=22, color="white")
        self.texto(MARGEN + 0.25, ALTO - 2.05, curso, tam=16, color="#D6E6F2")
        self.texto(MARGEN + 0.25, ALTO - 0.78, fecha, tam=16, color="white")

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
            sangria, bx = 0.34, x + 0.4 * nivel
            self.ax.text(bx, y + 0.02, "•" if nivel == 0 else "–", fontsize=t, fontweight="bold", color=AZUL_CLARO if nivel == 0 else GRIS, va="top")
            ancho_linea = ancho - sangria - 0.4 * nivel
            primera = self._ancho(negrita, t, "bold") * 1.05 + 0.3 * t / 72 if negrita else 0.0     # + un espacio (la medición lo recorta y subestima la negrita)
            lineas = self.envolver(resto, t, ancho_linea, primera=primera)
            if negrita:
                self.ax.text(bx + sangria, y, negrita, fontsize=t, fontweight="bold", color=TEXTO, va="top")
            paso = t * 1.32 / 72
            for i, linea in enumerate(lineas):
                self.ax.text(bx + sangria + (primera if i == 0 else 0), y + i * paso, linea, fontsize=t, color=TEXTO if nivel == 0 else "#444444", va="top")
            y += len(lineas) * paso + espacio
        return y

    def imagen(self, ruta, x, y, ancho_max, alto_max, pie=None):
        """Imagen ajustada al recuadro sin deformarla y centrada, con un pie opcional. Devuelve (ancho, alto) usados."""
        img = mpimg.imread(str(ruta))
        h, w = img.shape[:2]
        escala = min(ancho_max / w, alto_max / h)
        ww, hh = w * escala, h * escala
        px, py = x + (ancho_max - ww) / 2, y + (alto_max - hh) / 2
        self.ax.imshow(img, extent=(px, px + ww, py + hh, py), aspect="auto", interpolation="lanczos", zorder=2)
        if pie:
            self.texto(x + ancho_max / 2, py + hh + 0.06, pie, tam=11, color=GRIS, ancho=ancho_max, alinear="center", estilo="italic")
        self.ax.set_xlim(0, ANCHO)
        self.ax.set_ylim(ALTO, 0)
        return ww, hh

    def cifra(self, x, y, ancho, numero, descripcion, color=AZUL_CLARO, alto=1.5):
        """Recuadro con un número grande y una explicación corta."""
        self.ax.add_patch(Rectangle((x, y), ancho, alto, facecolor=FONDO_SUAVE, edgecolor=color, lw=1.4))
        self.texto(x + 0.18, y + 0.1, numero, tam=30, peso="bold", color=color)
        self.texto(x + 0.18, y + 0.82, descripcion, tam=12.5, ancho=ancho - 0.36)

    def tabla(self, x, y, columnas, filas, anchos, tam=14, negritas=(), alto_fila=0.46, izq=(0,)):
        """Tabla simple: encabezado azul y filas alternadas. `negritas` son índices de filas de datos a resaltar."""
        cx = x
        self.ax.add_patch(Rectangle((x, y), sum(anchos), alto_fila, color=AZUL, lw=0))
        for c, a in zip(columnas, anchos):
            j = columnas.index(c)
            self.ax.text(cx + (0.1 if j in izq else a / 2), y + alto_fila / 2, c, fontsize=tam, fontweight="bold", color="white",
                         va="center", ha="left" if j in izq else "center")
            cx += a
        for i, fila in enumerate(filas):
            yy = y + alto_fila * (i + 1)
            self.ax.add_patch(Rectangle((x, yy), sum(anchos), alto_fila, color=FONDO_SUAVE if i % 2 == 0 else "white", lw=0))
            cx = x
            for j, (c, a) in enumerate(zip(fila, anchos)):
                self.ax.text(cx + (0.1 if j in izq else a / 2), yy + alto_fila / 2, str(c), fontsize=tam, color=TEXTO, va="center",
                             ha="left" if j in izq else "center", fontweight="bold" if i in negritas else "normal")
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
                    fig.savefig(Path(carpeta_png) / f"{i:02d}.png", dpi=70, facecolor=fig.get_facecolor())
        for fig in self.paginas + [self._medidor]:
            plt.close(fig)
