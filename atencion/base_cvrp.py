"""Líneas base del VRP con capacidad (CVRP), en numpy y por instancia.

Una solución es una lista de rutas; cada ruta es la lista de clientes que atiende un vehículo, que sale del depósito
(nodo 0) y regresa a él. La capacidad vale 1 y las demandas ya vienen divididas entre la capacidad real.

  vecino_mas_cercano_cvrp  el cliente más cercano que todavía cabe; si ninguno cabe, regresa al depósito
  ahorros                  Clarke y Wright (1964), con ruido opcional en los ahorros para tener reinicios
  busqueda_local           2-opt dentro de cada ruta, reubicar un cliente y intercambiar dos clientes entre rutas
  mejor_conocida_cvrp      ahorros + búsqueda local, con reinicios de ahorros con ruido
"""
import numpy as np

EPS = 1e-6


def costo(D, rutas):
    total = 0.0
    for r in rutas:
        ext = [0] + list(r) + [0]
        total += float(D[ext[:-1], ext[1:]].sum())
    return total


def vecino_mas_cercano_cvrp(D, dem):
    n = len(D) - 1
    faltan, rutas, ruta, carga, actual = set(range(1, n + 1)), [], [], 0.0, 0
    while faltan:
        cabe = [c for c in faltan if carga + dem[c] <= 1 + EPS]
        if not cabe:
            rutas.append(ruta)
            ruta, carga, actual = [], 0.0, 0
            continue
        c = min(cabe, key=lambda x: D[actual, x])
        ruta.append(c)
        carga += dem[c]
        faltan.discard(c)
        actual = c
    return rutas + ([ruta] if ruta else [])


def ahorros(D, dem, ruido=0.0, rng=None):
    n = len(D) - 1
    i, j = np.triu_indices(n, 1)
    i, j = i + 1, j + 1
    s = D[0, i] + D[0, j] - D[i, j]
    if ruido:
        s = s * (1 + ruido * rng.uniform(-1, 1, len(s)))
    rutas = {c: [c] for c in range(1, n + 1)}
    carga = {c: float(dem[c]) for c in range(1, n + 1)}
    donde = {c: c for c in range(1, n + 1)}
    for k in np.argsort(-s):
        a, b = int(i[k]), int(j[k])
        ra, rb = donde[a], donde[b]
        if ra == rb or carga[ra] + carga[rb] > 1 + EPS:
            continue
        A, B = rutas[ra], rutas[rb]
        if A[-1] == a and B[0] == b:
            nueva = A + B
        elif A[0] == a and B[-1] == b:
            nueva = B + A
        elif A[0] == a and B[0] == b:
            nueva = A[::-1] + B
        elif A[-1] == a and B[-1] == b:
            nueva = A + B[::-1]
        else:
            continue
        rutas[ra], carga[ra] = nueva, carga[ra] + carga[rb]
        for c in B:
            donde[c] = ra
        del rutas[rb], carga[rb]
    return list(rutas.values())


def _dos_opt_ruta(D, ruta):
    """Un 2-opt dentro de la ruta (la mejor inversión de un tramo). True si mejoró."""
    if len(ruta) < 2:
        return False
    E = np.array([0] + ruta + [0])
    a, b = E[:-1], E[1:]
    dab = D[a, b]
    delta = D[a[:, None], a[None, :]] + D[b[:, None], b[None, :]] - dab[:, None] - dab[None, :]
    delta = np.where(np.triu(np.ones_like(delta, dtype=bool), 1), delta, 0.0)
    i, j = np.unravel_index(int(delta.argmin()), delta.shape)
    if delta[i, j] >= -1e-9:
        return False
    ruta[i:j] = ruta[i:j][::-1]                  # E[i+1..j] son las posiciones i..j-1 de la ruta
    return True


def _reubicar(D, dem, rutas, carga):
    """Pasa un cliente a la mejor posición de otra ruta (o de la suya) si el recorrido baja."""
    for a, ra in enumerate(rutas):
        for i, c in enumerate(ra):
            ant, sig = (ra[i - 1] if i else 0), (ra[i + 1] if i + 1 < len(ra) else 0)
            quita = D[ant, c] + D[c, sig] - D[ant, sig]
            for b, rb in enumerate(rutas):
                if b != a and carga[b] + dem[c] > 1 + EPS:
                    continue
                resto = ra[:i] + ra[i + 1:] if b == a else rb
                ext = np.array([0] + resto + [0])
                costos = D[ext[:-1], c] + D[c, ext[1:]] - D[ext[:-1], ext[1:]]
                j = int(costos.argmin())
                if costos[j] < quita - 1e-9:
                    if a == b:
                        rutas[a] = resto[:j] + [c] + resto[j:]
                    else:
                        del ra[i]
                        rb.insert(j, c)
                        carga[a] -= dem[c]
                        carga[b] += dem[c]
                    return True
    return False


def _intercambiar(D, dem, rutas, carga):
    """Intercambia un cliente de una ruta con uno de otra si el recorrido baja y las dos siguen cabiendo."""
    for a in range(len(rutas)):
        ra = rutas[a]
        for b in range(a + 1, len(rutas)):
            rb = rutas[b]
            eb = np.array([0] + rb + [0])
            p2, c2, n2 = eb[:-2], eb[1:-1], eb[2:]
            dem2 = dem[c2]
            for i, c1 in enumerate(ra):
                p1, n1 = (ra[i - 1] if i else 0), (ra[i + 1] if i + 1 < len(ra) else 0)
                viejo = D[p1, c1] + D[c1, n1] + D[p2, c2] + D[c2, n2]
                nuevo = D[p1, c2] + D[c2, n1] + D[p2, c1] + D[c1, n2]
                cabe = (carga[a] - dem[c1] + dem2 <= 1 + EPS) & (carga[b] - dem2 + dem[c1] <= 1 + EPS)
                delta = np.where(cabe, nuevo - viejo, 0.0)
                j = int(delta.argmin())
                if delta[j] < -1e-9:
                    carga[a], carga[b] = carga[a] - dem[c1] + dem2[j], carga[b] - dem2[j] + dem[c1]
                    ra[i], rb[j] = int(c2[j]), c1
                    return True
    return False


def busqueda_local(D, dem, rutas):
    rutas = [list(r) for r in rutas if r]
    carga = [float(dem[r].sum()) for r in rutas]
    while True:
        mejoro = False
        for r in rutas:
            while _dos_opt_ruta(D, r):
                mejoro = True
        if _reubicar(D, dem, rutas, carga) or _intercambiar(D, dem, rutas, carga):
            mejoro = True
            vacias = [k for k, r in enumerate(rutas) if not r]
            for k in reversed(vacias):
                del rutas[k], carga[k]
        if not mejoro:
            return rutas


def mejor_conocida_cvrp(D, dem, reinicios=10, ruido=0.2, semilla=0):
    """(costo, rutas) del mejor de: ahorros + búsqueda local y `reinicios` ahorros con ruido + búsqueda local."""
    rng = np.random.default_rng(semilla)
    mejor = busqueda_local(D, dem, ahorros(D, dem))
    mejor_costo = costo(D, mejor)
    for _ in range(reinicios):
        r = busqueda_local(D, dem, ahorros(D, dem, ruido, rng))
        c = costo(D, r)
        if c < mejor_costo - 1e-12:
            mejor, mejor_costo = r, c
    return mejor_costo, mejor


def rutas_del_modelo(ruta, n_clientes):
    """Parte la secuencia del modelo (con ceros = depósito) en rutas de clientes."""
    rutas, actual = [], []
    for x in ruta:
        if x == 0:
            if actual:
                rutas.append(actual)
            actual = []
        else:
            actual.append(int(x))
    if actual:
        rutas.append(actual)
    return rutas
