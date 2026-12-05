# Bitácora

Registro de lo que se hizo y por qué, en orden. Proyecto final de Procesamiento del Lenguaje Natural 2026-2 (UNAM, FI),
entrega el 2026-12-05 a las 10:00. Todo parte de la propuesta «Redes de atención sobre grafos para rutas de distancia y
tiempo mínimos en puntos dispersos, con evaluación distribucional» (sección 6 de la propuesta = protocolo de evaluación).

## 2026-12-04

- **Alcance**: el proyecto sale de la propuesta, no del trabajo de tráfico en la CDMX (`16_Rutas_Trafico`), que quedó solo
  como referencia de dónde se sacó información (calles de OpenStreetMap para la distribución «ciudad»).
- **Datos** (`atencion/datos.py`): cuatro distribuciones con semilla fija (uniforme, agrupada, densidad variable, ciudad) y
  demandas del CVRP como en Kool et al. (2019). Por qué: la propuesta pide sintéticos agrupados y de densidad variable, y
  una ciudad real; TSPLIB no se pudo (sin descargas aprobadas).
- **Líneas base del TSP** (`atencion/base.py`): vecino más cercano, 2-opt, Or-opt, búsqueda local e ILS, todo por lotes en
  torch. Por qué: no hay numba ni compilador de C; en lotes en GPU 1\,000 instancias cuestan segundos.
- **Referencia** (`atencion/referencia.py`): Held–Karp exacto en GPU para n ≤ 20 e ILS para n mayores (Concorde/LKH no están
  instalados). Se mide qué tan buena es la ILS contra el exacto y contra una ILS más larga.
- **Modelo** (`atencion/modelo.py`): codificador de atención (3 capas, 8 cabezas, d = 128) y decodificador autorregresivo
  con máscara, para TSP y CVRP (capacidad restante y depósito).
- **Entrenamiento** (`atencion/entrenar.py`): REINFORCE con la media de 16 muestras como línea base y currículo de
  tamaños, solo uniforme y n ≤ 50 (TSP: 39 000 pasos; CVRP: 23 000).
- **Error encontrado y corregido**: `torch.cdist` con más de 25 puntos usa un atajo por multiplicación de matrices que deja
  la matriz de distancias asimétrica y con diagonal distinta de cero; la búsqueda local del CVRP ciclaba para siempre en
  una instancia de n = 50. Ahora `datos.distancias` usa el modo exacto y hay una prueba. Las referencias guardadas se
  versionaron (`_v2`) para no reutilizar las viejas.
- **CVRP**: sin resolvedor fuerte instalado, la referencia es la mejor solución conocida entre los métodos (cota superior).
  Las líneas base (ahorros de Clarke–Wright + búsqueda local con reinicios) dan el óptimo exacto en 29 de 30 instancias
  de 7 clientes (prueba contra fuerza bruta).
- **Costo bicriterio** (`atencion/tiempo.py`): c = (1 − λ)·distancia + λ·tiempo con velocidades sintéticas; una sola red
  recibe λ como rasgo y se entrena con λ al azar, así que el frente de Pareto se recorre cambiando λ.
- **Evaluación** (`atencion/evaluar.py`, `evaluar_cvrp.py`, `estadistica.py`): distribución completa del gap, bootstrap,
  greedy y mejor de k por separado, desglose por tamaño y distribución, diferencias pareadas.
- **Informe**: se usa la plantilla de LaTeX de la materia; las cifras del texto salen de `informe/numeros.tex`, que genera
  `atencion/figuras.py` a partir de los resultados, para que el texto no se desfase de las tablas.

Pendiente a esta hora: evaluación completa con los modelos ya entrenados, figuras finales, informe y presentación.
No hubo descargas (OR-Tools, TSPLIB, LKH, MiKTeX, python-pptx) porque no se aprobaron.
