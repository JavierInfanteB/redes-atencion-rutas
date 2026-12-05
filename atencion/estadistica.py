"""Resumen de una distribución de gaps (propuesta, 6.2 a 6.4): no un solo número, sino media, mediana, media
recortada, rango intercuartílico, percentiles 90 y 95, e intervalos de confianza por bootstrap."""
import numpy as np
from scipy import stats

BOOTSTRAP = 10000


def _a_numpy(x):
    return np.asarray(x.detach().cpu() if hasattr(x, "detach") else x, dtype=np.float64)


def resumen(gap, bootstrap=BOOTSTRAP, semilla=0):
    """gap en porcentaje, una entrada por instancia."""
    g = _a_numpy(gap)
    rng = np.random.default_rng(semilla)
    muestras = g[rng.integers(0, len(g), (bootstrap, len(g)))]
    medias, medianas = muestras.mean(1), np.median(muestras, 1)
    q1, mediana, q3, p90, p95 = np.percentile(g, [25, 50, 75, 90, 95])
    return {"instancias": int(len(g)), "media": float(g.mean()),
            "ic_media": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))],
            "mediana": float(mediana), "ic_mediana": [float(np.percentile(medianas, 2.5)), float(np.percentile(medianas, 97.5))],
            "media_recortada": float(stats.trim_mean(g, 0.1)), "q1": float(q1), "q3": float(q3), "iqr": float(q3 - q1),
            "p90": float(p90), "p95": float(p95), "maximo": float(g.max()), "en_el_optimo": float((g < 1e-4).mean() * 100)}


def diferencia_pareada(gap_a, gap_b, bootstrap=BOOTSTRAP, semilla=0):
    """Gap medio de A menos el de B sobre las mismas instancias, con IC al 95 % por bootstrap: si el intervalo no
    contiene al 0, la diferencia entre los dos métodos es real y no ruido de las instancias elegidas."""
    d = _a_numpy(gap_a) - _a_numpy(gap_b)
    rng = np.random.default_rng(semilla)
    medias = d[rng.integers(0, len(d), (bootstrap, len(d)))].mean(1)
    return {"diferencia": float(d.mean()), "ic": [float(np.percentile(medias, 2.5)), float(np.percentile(medias, 97.5))]}
