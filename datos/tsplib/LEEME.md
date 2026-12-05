# TSPLIB

Diecinueve instancias simétricas del TSP con óptimo conocido, de 51 a 200 ciudades, tomadas de TSPLIB
(G. Reinelt, «TSPLIB — A traveling salesman problem library», ORSA Journal on Computing 3(4), 1991;
http://comopt.ifi.uni-heidelberg.de/software/TSPLIB95/). Se usan sin cambios, solo con fines de investigación y
docencia, y se bajaron el 2026-12-05 de ese sitio.

- Los archivos `*.tsp.gz` son los originales (formato TSPLIB, `EDGE_WEIGHT_TYPE: EUC_2D`).
- `optimos.json` trae la longitud óptima publicada de cada una.
- La distancia de TSPLIB entre dos ciudades es la euclidiana **redondeada al entero más cercano**; así se miden todos
  los métodos sobre estas instancias (`atencion/evaluar_tsplib.py`).
