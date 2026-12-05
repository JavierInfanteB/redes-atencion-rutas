#!/bin/bash
# espera a que termine el entrenamiento del TSP y corre las evaluaciones finales, una a la vez (tiempos limpios)
cd "C:/Users/bonan/OneDrive/Documentos/Proyectos_bonais/17_Redes_Atencion_Rutas"
while powershell -c "if (Get-Process -Id 3876 -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }"; do sleep 5; done
export PYTHONIOENCODING=utf-8
python -u -m atencion.evaluar tsp > resultados/tsp_eval.log 2>&1
python -u -m atencion.evaluar_cvrp --trabajadores 14 > resultados/cvrp_eval.log 2>&1
python -u -m atencion.tiempo evaluar > resultados/tsp_tiempo_eval.log 2>&1
echo terminado > resultados/cadena_final.fin
