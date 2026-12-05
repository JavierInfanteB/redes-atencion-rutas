# Redes de atención sobre grafos para rutas de distancia y tiempo mínimos en puntos dispersos, con evaluación distribucional

Proyecto final de Procesamiento del Lenguaje Natural 2026-2 (UNAM, Facultad de Ingeniería). Autor: Javier de Jesus
Infante Martinez. Parte de la propuesta de investigación del mismo nombre.

Un modelo de atención (codificador sobre el grafo completo y decodificador autorregresivo, como en Kool, van Hoof y
Welling, 2019) arma rutas para el **TSP** y el **VRP con capacidad (CVRP)**, con costo de distancia y de tiempo. Se entrena
con REINFORCE solo con puntos uniformes y n ≤ 50, y se mide **sin sesgo** (sección 6 de la propuesta): el gap de
optimalidad contra una referencia por instancia, como distribución completa y no como un solo número.

## Qué hay

| Carpeta | Contenido |
|---|---|
| `Redes_Atencion_Rutas.ipynb` | Cuaderno de Jupyter, ya ejecutado: muestra cómo corre el código (rutas, gap, CVRP, distancia y tiempo) |
| `atencion/` | El código: datos, líneas base, modelo, entrenamiento, evaluación, figuras |
| `tests/` | Pruebas (`python -m unittest discover tests`) |
| `modelos/` | Modelos entrenados (`tsp.pt`, `cvrp.pt`, `tsp_tiempo.pt`) |
| `resultados/` | Registros de entrenamiento, resultados de evaluación (`*.json`) y gaps por instancia (`*_gaps.npz`) |
| `informe/` | El informe en la plantilla de LaTeX de la materia, con sus figuras y tablas |
| `presentacion/` | La presentación (PDF, sin código) y lo que la genera |
| `datos/` | Muestra de 5 000 cruces de la CDMX, solo sus coordenadas (OpenStreetMap, © colaboradores de OpenStreetMap, ODbL), y `datos/tsplib/`: 19 instancias de TSPLIB con su óptimo publicado |
| `BITACORA.md` | Qué se hizo y por qué |

## Módulos de `atencion/`

- `datos.py`: instancias con semilla fija (uniforme, agrupada, densidad variable, ciudad) y demandas del CVRP.
- `base.py`, `base_cvrp.py`: líneas base (vecino más cercano, 2-opt, Or-opt, búsqueda local iterada; ahorros de Clarke y
  Wright y búsqueda local para el CVRP), todas por lotes o por instancia sin depender de nada fuera de torch y numpy.
- `referencia.py`: óptimo exacto (Held–Karp en GPU, n ≤ 20) o mejor ruta de una ILS larga (n mayores).
- `modelo.py`: el modelo de atención para TSP y CVRP. `entrenar.py`: REINFORCE con línea base de la media de K muestras y
  currículo de tamaños. `tiempo.py`: el TSP con costo (1 − λ)·distancia + λ·tiempo, un modelo para cualquier λ.
- `ortools_base.py`: OR-Tools (búsqueda local guiada, con límite de tiempo por instancia) como línea base externa del TSP y el CVRP.
- `evaluar_tsplib.py`: las 19 instancias de TSPLIB (51 a 200 ciudades) contra su óptimo publicado, con la métrica de TSPLIB
  (distancia euclidiana redondeada).
- `evaluar.py`, `evaluar_cvrp.py`, `estadistica.py`: evaluación distribucional (media, mediana, media recortada, RIC, P90,
  P95, bootstrap con 10 000 remuestreos, greedy y mejor de k por separado, desglose por tamaño y distribución).
- `figuras.py`, `figuras_rutas.py`: figuras, tablas y cifras del informe a partir de `resultados/`.

## Cómo reproducirlo

Necesita Python 3.12 y una GPU con CUDA (con CPU funciona, mucho más lento).

```powershell
pip install -r requirements.txt
python -m unittest discover tests                  # pruebas
python -m atencion.exportar_ciudad                 # solo si se quiere rehacer la muestra de la CDMX
python -m atencion.entrenar tsp --escala 3         # ~90 min en una RTX 5070 Ti
python -m atencion.entrenar cvrp --escala 2        # ~85 min
python -m atencion.tiempo entrenar                 # ~27 min (costo de distancia y tiempo)
python -m atencion.evaluar referencia              # qué tan buena es la referencia ILS
python -m atencion.evaluar tsp                     # evaluación completa del TSP
python -m atencion.evaluar_cvrp                    # evaluación completa del CVRP
python -m atencion.evaluar tsp --ortools           # TSP con OR-Tools (menos instancias por celda; tsp_ortools.json)
python -m atencion.evaluar_cvrp --ortools          # CVRP con OR-Tools (cvrp_ortools.json)
python -m atencion.evaluar_tsplib                  # 19 instancias de TSPLIB contra su óptimo publicado (tsplib.json)
python -m atencion.tiempo evaluar                  # frente de Pareto distancia–tiempo
python -m atencion.figuras                         # figuras, tablas y numeros.tex del informe
python -m atencion.figuras_rutas                   # figuras de las rutas (evaluación cualitativa)
python -m presentacion.generar                     # la presentación
```

Para ver el código correr sin entrenar nada, el cuaderno usa los modelos de `modelos/` (con GPU tarda unos 2 minutos):

```powershell
pip install jupyter
jupyter notebook Redes_Atencion_Rutas.ipynb
```

El informe se compila con LaTeX (`pdflatex`, `bibtex`, `pdflatex`, `pdflatex`) dentro de `informe/`, o subiendo esa carpeta
a Overleaf con `informe.tex` como documento principal (`informe_parte*.tex` y `informe_conclusiones.tex` son sus secciones;
`numeros.tex` y `tablas/` los genera `atencion/figuras.py`). Sin LaTeX a la mano, `python informe/verificar.py` revisa
llaves, entornos, citas, referencias cruzadas, figuras y cifras, y que el resumen tenga menos de 300 palabras.
`informe/informe.pdf` es el informe ya compilado (Tectonic 0.17, 21 páginas, sin errores ni referencias sin resolver).

## Resultados en una línea

Dentro de lo entrenado (n = 50, puntos uniformes) el modelo con mejor de 128 rutas y búsqueda local queda a 0.49 % de la
referencia, contra 1.85 % del 2-opt con Or-opt. Fuera (n = 100 y 200, puntos agrupados) el modelo solo se degrada mucho,
muestrear más rutas empeora y la búsqueda local corrige casi todo, así que el modelo aporta poco. Contra OR-Tools y en 19
instancias de TSPLIB pasa lo mismo: el modelo con búsqueda local no se distingue del 2-opt con Or-opt, y OR-Tools es más
preciso pero tarda segundos en vez de milisegundos. Con distancia y tiempo el modelo responde a λ en el sentido correcto,
pero con velocidades por punto el compromiso es angosto. Los detalles, con
la distribución completa del gap y sus intervalos, están en el informe.

## Lo que este trabajo no hace

- No usa Concorde ni LKH (hay que compilarlos). La referencia del TSP es exacta hasta n = 20 y una búsqueda local iterada
  larga después; la del CVRP es la mejor solución conocida entre los métodos. Los gaps medidos son por eso cotas inferiores
  de los gaps verdaderos; el informe mide qué tan buena es la referencia y, con TSPLIB (19 instancias con óptimo
  publicado), la contrasta con el óptimo verdadero.
- OR-Tools y TSPLIB sí se usan, pero con menos instancias por celda (50 a 100) y, en OR-Tools, con un límite de tiempo por
  instancia (0.5 a 10 s): su posición frente al modelo depende de ese presupuesto.
- De la CDMX solo se usan las coordenadas de los cruces (puntos con distancia euclidiana): no se modelan velocidades por
  calle, tiempos de viaje reales, multas ni otros factores del tránsito (demasiados parámetros para este alcance).
- Las velocidades del costo de tiempo son sintéticas (centro lento, periferia rápida), no de OSRM ni de OpenStreetMap.
- No hay ventanas de tiempo (la propuesta las menciona como característica posible del nodo).
