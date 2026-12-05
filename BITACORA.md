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

## 2026-12-05 (madrugada): evaluaciones finales, informe y presentación

- **Evaluaciones finales** con la GPU libre, una tras otra (`resultados/cadena_final.sh`), para que los tiempos no se
  contaminen: TSP, CVRP y distancia–tiempo. Se reentrenó el TSP antes (39 000 pasos, 90 min), CVRP 84 min y distancia–tiempo 27 min.
- **Resultado principal (honesto)**: el modelo es bueno solo dentro de lo entrenado (n = 50 uniforme, 0.49 % con mejor de 128 +
  búsqueda local contra 1.85 % del 2-opt con Or-opt). Con n = 100 y 200 y con puntos agrupados se degrada mucho, muestrear más
  rutas empeora (fuera de la distribución lo más probable es mejor que sacar rutas) y la búsqueda local lo corrige casi todo.
- **Costo bicriterio**: con velocidad por punto el frente de Pareto sale angosto (la referencia mueve la distancia menos de 0.3 %
  entre λ = 0 y 1). Se probó con cuatro campos de velocidad distintos (centro hasta 20 veces más lento) y el compromiso sigue
  siendo de ~1 % del tiempo: es estructural, hay que pasar por todos los puntos. No se reentrenó; se reporta tal cual y se anota
  que un frente amplio pide tiempos por calle.
- **Cifras del texto**: `atencion/figuras.py` genera `informe/numeros.tex` (más de 4 000 macros `\num{...}`) con los resultados, las
  diferencias pareadas, las etapas del entrenamiento y las cifras de las rutas cualitativas; el texto no tiene números a mano.
- **Informe** (`informe/informe.tex` + `informe_parte*.tex` + `informe_conclusiones.tex`): no hay LaTeX instalado, así que no
  se pudo compilar aquí; `informe/verificar.py` hace una revisión estática (entornos, llaves, citas, etiquetas, figuras, cifras,
  resumen de 280 palabras). Se compila en Overleaf subiendo la carpeta `informe/`.
- **Presentación**: PDF de 20 diapositivas hecho con matplotlib (sin código ni capturas), `python -m presentacion.generar`.
- **Pruebas**: 39 pasan. **Errores de herramienta**: las barras invertidas de LaTeX escritas con scripts de Python por heredoc se
  corrompían en esta consola; los textos de LaTeX se editaron con la herramienta de edición, no con scripts.
- **Sin descargas** (OR-Tools, TSPLIB, LKH, Concorde, MiKTeX, python-pptx): no se aprobaron.

## 2026-12-05: informe compilado y maquetación

- **Compilación**: con Tectonic 0.17 (binario oficial de GitHub, sin instalar nada en el sistema) se compiló por primera vez el
  informe desde el contenido del zip de Overleaf: 18 páginas, sin errores, sin citas ni referencias sin resolver, un solo aviso
  de caja vacía en la tabla de alcance. `informe/informe.pdf` queda en el repo.
- **Defecto encontrado al verlo**: todas las figuras y tablas estaban con `[t]`, así que se acumulaban después de las
  referencias (tablas 7 y 8 en medio de la bibliografía). Ahora `[!htbp]` y `placeins` con `[section]` (no pasan de una
  sección a otra) más un `\FloatBarrier` antes de la bibliografía.
- **Tabla 5** salía en letra diminuta (diez columnas reducidas con `resizebox`); ahora cada celda trae «modelo + búsqueda local /
  2-opt con Or-opt» y cabe a tamaño normal. Las cifras no cambian.
- **Figura 12**: más espacio entre filas, para que los títulos de tres líneas no toquen el eje de arriba. Se regeneró la
  presentación para que use la misma imagen; los resultados (`resultados/*.json`) quedaron idénticos.
- **Lo que no se pudo comprobar**: Tectonic usa XeTeX y Overleaf pdfLaTeX; el contenido es el mismo y no usa nada propio de un
  motor, pero la paginación puede variar un poco.

## 2026-12-05: cuaderno de Jupyter

- **Qué**: `Redes_Atencion_Rutas.ipynb`, para ver cómo corre el código: carga los modelos de `modelos/`, arma rutas del TSP
  (seis métodos sobre la misma instancia), mide la distribución del gap con 300 instancias (misma función `metodos` de la
  evaluación del informe), muestra qué pasa fuera de lo entrenado, el CVRP y el costo de distancia y tiempo, y lee la tabla
  completa de `resultados/tsp.json`. Se guardó ya ejecutado (2 min con GPU); no usa código nuevo, solo el de `atencion/`.
- **Por qué esa instancia**: la primera que se probó (semilla 2026, una sola) salió tan fácil que todos los métodos daban la
  misma ruta y no mostraba nada; se generan 40 y se dibuja la 28, donde sí difieren (se dice en el cuaderno).
- **CVRP**: la primera versión llamaba "mejor conocida" a los ahorros con reinicios, y el modelo con búsqueda local la superaba
  (-0.5 %). Ahora la referencia es la menor de las cuatro soluciones, como en el informe.
- **Honestidad**: la tabla de λ del cuaderno muestra que distancia y tiempo casi no cambian (milésimas); se dice así en el texto.
- **Pruebas**: el cuaderno corrió sin errores con nbconvert; sus cifras coinciden con el informe (por ejemplo n = 200 uniforme,
  mejor de 128: 29.6 % contra 29.66 %).


## 2026-12-05: OR-Tools, TSPLIB y alcance de la ciudad

- **Qué se agregó**: se bajaron y se integraron OR-Tools (`atencion/ortools_base.py`, búsqueda local guiada con límite de
  tiempo por instancia, una matriz de distancias entera registrada una sola vez porque el callback de Python era muy lento) y
  19 instancias de TSPLIB con su óptimo publicado (`datos/tsplib/`, `atencion/evaluar_tsplib.py`, métrica EUC_2D redondeada).
  Salen `resultados/tsp_ortools.json`, `cvrp_ortools.json` y `tsplib.json` (con sus `*_gaps.npz`), tablas, figura 10 y la
  subsección 3.7 del informe; el informe pasa a 21 páginas (se relajaron las fracciones de figuras flotantes (topfraction, floatpagefraction) para que las figuras altas no ocupen solas una página).
- **Lo que se encontró** (sin maquillar): OR-Tools es el más preciso con TSP n ≤ 50 y CVRP n = 20, pero tarda segundos contra
  milisegundos; con n ≥ 100 y el tiempo que se le dio, el modelo con búsqueda local lo iguala o lo supera. En TSPLIB el modelo
  solo falla (21.7 %), con búsqueda local queda en 2.35 % (no se distingue del 2-opt con Or-opt, 2.63 %) y OR-Tools con 10 s en
  0.99 %. Una corrida de la ILS queda a 0.39 % del óptimo verdadero, lo que respalda la holgura de la referencia sintética.
- **Alcance de la ciudad**: del lado de la CDMX solo se usan las coordenadas de los cruces. No se modelan velocidades por
  calle, tiempos de viaje reales, multas ni otros factores del tránsito (demasiados parámetros para esta propuesta); queda
  dicho en el resumen de alcance, en las limitaciones, en las conclusiones, en el README y en la presentación.
- **Presentación**: 22 diapositivas (nueva «Instancias reales: TSPLIB» y la de OR-Tools); se actualizaron limitaciones,
  conclusiones y referencias (Reinelt, OR-Tools, búsqueda local guiada).
- **Trampas**: `rm` de archivos de prueba quedó denegado y se respetó (no se borra nada); los scripts de Python por heredoc
  siguen corrompiendo barras invertidas, así que el LaTeX se edita con la herramienta de edición; una figura flotante sola en
  su página dejaba una página casi vacía (la figura 9 pasó a `[!t]`).
- **Memoria**: se borró de la memoria la asociación de estos proyectos con rutas entre farmacias; no tienen nada que ver.

## 2026-12-05: presentación reducida a 14 diapositivas

- **Por qué**: Javier pidió que no fueran tantas y que quedara solo lo importante: de dónde salen los datos, qué parámetros se
  usaron y qué modelo se usó de verdad. Pasó de 22 a 14 diapositivas.
- **Nuevas**: «El problema y lo que se hizo», «De dónde salen los datos» (entrenamiento, evaluación sintética, cruces de la CDMX,
  TSPLIB y velocidades sintéticas), «El modelo que se usó» (3 capas, 8 cabezas, 128 dimensiones, capa interna de 512; la cantidad
  de parámetros se cuenta sobre `atencion/modelo.py`, no a mano) y «Cómo se entrenó» (REINFORCE, K = 16, lotes de 256, Adam
  3e-4, currículo, pasos y minutos leídos de los registros).
- **Fundidas**: la referencia y los criterios en «Cómo se mide»; TSP dentro de lo entrenado con «un solo número engaña»;
  OR-Tools con TSPLIB; las dos evaluaciones cualitativas; conclusiones con limitaciones. Se quitaron la comparación de
  greedy y mejor de k como diapositiva aparte y las diapositivas de «De dónde se parte» y «Objetivo» (su contenido quedó en la
  primera).
- **Trampa de revisión**: las vistas PNG (`--vista`, a 70 ppp) muestran los textos en negrita pegados al texto siguiente, pero
  en el PDF el espacio está bien; se revisó el PDF real renderizado, no las vistas. El `%` ya no se separa de su número.

## 2026-12-05: presentación con diseño nuevo

- **Qué**: Javier pidió que quedaran «frescas»; se rehízo el aspecto de las 14 diapositivas sin cambiar el contenido. Portada oscura
  con una ruta dibujada sobre puntos (el motivo del trabajo), título con etiqueta de sección y una ruta tenue en la esquina,
  tarjetas con sombra suave para datos, modelo, entrenamiento, resultados y conclusiones, cifras grandes de color (los mismos
  azul, verde y naranja de las gráficas), tablas con el renglón destacado y las imágenes sobre tarjetas blancas.
- **Dónde**: el diseño vive en `presentacion/diapositivas.py` (tarjeta, cifra, cifra_linea, tabla, imagen) y el contenido en
  `presentacion/generar.py`; `python -m presentacion.generar` rehace el PDF.
- **Revisión**: se miró el PDF renderizado página por página; se corrigieron textos pegados al borde de su tarjeta, una imagen
  que tocaba el pie, cifras apretadas (ahora en una línea) y los miles que se partían (se usa espacio duro).
