"""Líneas base para el TSP: vecino más cercano, 2-opt, Or-opt y búsqueda local iterada (ILS), todas por lotes en
torch (cientos de instancias a la vez, en CPU o GPU).

Una ruta es una permutación [B, n] de los nodos; se cierra sola (del último nodo vuelve al primero).
"""
import torch

INF = float("inf")
EPS = 1e-7
ELEMENTOS_POR_LOTE = 2 * 10 ** 7      # tope de B·n·n por paso, para no gastar toda la memoria


def longitud(d, ruta):
    """Largo de cada ruta cerrada: d [B, n, n], ruta [B, n] -> [B]."""
    b = torch.arange(len(ruta), device=ruta.device)[:, None]
    return d[b, ruta, ruta.roll(-1, 1)].sum(1)


def vecino_mas_cercano(d):
    """Desde el nodo 0, siempre al más cercano de los que faltan."""
    B, n, _ = d.shape
    b = torch.arange(B, device=d.device)
    visitado = torch.zeros(B, n, dtype=torch.bool, device=d.device)
    visitado[:, 0] = True
    actual = torch.zeros(B, dtype=torch.long, device=d.device)
    ruta = [actual]
    for _ in range(n - 1):
        actual = d[b, actual].masked_fill(visitado, INF).argmin(1)
        visitado[b, actual] = True
        ruta.append(actual)
    return torch.stack(ruta, 1)


def _lotes(B, n):
    paso = max(1, ELEMENTOS_POR_LOTE // (n * n))
    return [slice(i, min(i + paso, B)) for i in range(0, B, paso)]


def _par(plano, x, y, n):
    """d[x, y] con índices que se difunden a [A, n, n]; `plano` es d de [A, n·n]."""
    return plano.gather(1, (x * n + y).reshape(len(plano), -1)).view(len(plano), n, n)


# ---------------------------------------------------------------- 2-opt ----------

def _dos_opt_paso(d, t):
    """Mejor inversión de un tramo para cada ruta de t [A, n]: (delta, i, j) con la inversión de t[i+1..j]."""
    A, n = t.shape
    plano = d.reshape(A, -1)
    idx = torch.arange(n, device=t.device)
    a, b = t, t.roll(-1, 1)
    arista = plano.gather(1, a * n + b)
    delta = (_par(plano, a[:, :, None], a[:, None, :], n) + _par(plano, b[:, :, None], b[:, None, :], n)
             - arista[:, :, None] - arista[:, None, :])
    i, j = idx[:, None], idx[None, :]
    valido = (j > i + 1) & ~((i == 0) & (j == n - 1))
    mejor, k = delta.masked_fill(~valido, INF).view(A, -1).min(1)
    return mejor, k // n, k % n


def dos_opt(d, ruta, max_iter=None):
    """2-opt de mejor mejora hasta que ninguna inversión acorte la ruta (o `max_iter` pasos)."""
    ruta = ruta.clone()
    B, n = ruta.shape
    if n < 5:
        return ruta
    idx = torch.arange(n, device=d.device)[None]
    activos = torch.arange(B, device=d.device)
    for _ in range(max_iter or 10 * n):
        if len(activos) == 0:
            break
        siguientes = []
        for lote in _lotes(len(activos), n):
            sel = activos[lote]
            t = ruta[sel]
            delta, i, j = _dos_opt_paso(d[sel], t)
            mejora = delta < -EPS
            if mejora.any():
                i, j = i[mejora, None], j[mejora, None]
                fuente = torch.where((idx > i) & (idx <= j), i + 1 + j - idx, idx.expand_as(i + idx))
                ruta[sel[mejora]] = t[mejora].gather(1, fuente)
                siguientes.append(sel[mejora])
        activos = torch.cat(siguientes) if siguientes else activos[:0]
    return ruta


# ---------------------------------------------------------------- Or-opt ----------

def _or_opt_paso(d, t):
    """Mejor movimiento de un segmento de 1 a 3 nodos (en su sentido o invertido) a otro lugar de la ruta, para
    cada ruta de t [A, n]: (delta, k, L, invertido) con k = i·n + j: el segmento que empieza en la posición i se
    pone entre las posiciones j y j + 1."""
    A, n = t.shape
    plano = d.reshape(A, -1)
    idx = torch.arange(n, device=t.device)
    a, b = t, t.roll(-1, 1)                                       # t[j] y t[j + 1]
    arista = plano.gather(1, a * n + b)                            # d(t[j], t[j + 1])
    rel = (idx[None, :] - idx[:, None]) % n                        # (j - i) mod n
    candidatos = []
    for L in (1, 2, 3):
        if n < L + 3:
            continue
        s0, sl, prev, nxt = t, t.roll(-(L - 1), 1), t.roll(1, 1), t.roll(-L, 1)
        quita = (plano.gather(1, prev * n + s0) + plano.gather(1, sl * n + nxt) - plano.gather(1, prev * n + nxt))
        valido = (rel >= L) & (rel <= n - 2)
        base = arista[:, None, :] + quita[:, :, None]
        for invertido in ((False, True) if L > 1 else (False,)):
            p, q = (sl, s0) if invertido else (s0, sl)
            anade = _par(plano, a[:, None, :], p[:, :, None], n) + _par(plano, q[:, :, None], b[:, None, :], n)
            m, k = (anade - base).masked_fill(~valido, INF).view(A, -1).min(1)
            candidatos.append((m, k, L, invertido))
    if not candidatos:
        return torch.full((A,), INF, device=t.device), torch.zeros(A, dtype=torch.long, device=t.device), \
            torch.ones(A, dtype=torch.long, device=t.device), torch.zeros(A, dtype=torch.bool, device=t.device)
    valores = torch.stack([c[0] for c in candidatos], 1)
    mejor, c = valores.min(1)
    ks = torch.stack([c_[1] for c_ in candidatos], 1).gather(1, c[:, None])[:, 0]
    Ls = torch.tensor([c_[2] for c_ in candidatos], device=t.device)[c]
    invs = torch.tensor([c_[3] for c_ in candidatos], device=t.device)[c]
    return mejor, ks, Ls, invs


def _aplicar_or(t, k, L, inv):
    """Hace el movimiento de _or_opt_paso: se gira la ruta para que el segmento quede al inicio y se reordena."""
    A, n = t.shape
    idx = torch.arange(n, device=t.device)[None]
    i, j = (k // n)[:, None], (k % n)[:, None]
    t1 = t.gather(1, (idx + i) % n)
    jr, Lc = (j - i) % n, L[:, None]
    sp = idx - (jr - Lc + 1)
    en_segmento = (idx > jr - Lc) & (idx <= jr)
    fuente = torch.where(idx <= jr - Lc, idx + Lc,
                         torch.where(en_segmento, torch.where(inv[:, None], Lc - 1 - sp, sp), idx))
    return t1.gather(1, fuente.clamp(0, n - 1))


def or_opt(d, ruta, max_iter=None):
    """Or-opt de mejor mejora (segmentos de 1 a 3 nodos, en su sentido o invertidos)."""
    ruta = ruta.clone()
    B, n = ruta.shape
    if n < 5:
        return ruta
    activos = torch.arange(B, device=d.device)
    for _ in range(max_iter or 10 * n):
        if len(activos) == 0:
            break
        siguientes = []
        for lote in _lotes(len(activos), n):
            sel = activos[lote]
            t = ruta[sel]
            delta, k, L, inv = _or_opt_paso(d[sel], t)
            mejora = delta < -EPS
            if mejora.any():
                ruta[sel[mejora]] = _aplicar_or(t[mejora], k[mejora], L[mejora], inv[mejora])
                siguientes.append(sel[mejora])
        activos = torch.cat(siguientes) if siguientes else activos[:0]
    return ruta


def busqueda_local(d, ruta):
    """2-opt y Or-opt, uno tras otro, hasta que ninguno mejore."""
    ruta = ruta.clone()
    antes = longitud(d, ruta)
    while True:
        ruta = or_opt(d, dos_opt(d, ruta))
        ahora = longitud(d, ruta)
        if (antes - ahora).max() < EPS:
            return ruta
        antes = ahora


# ---------------------------------------------------------------- búsqueda local iterada ----------

def perturbar(ruta, g):
    """Cambia de lugar dos tramos contiguos (de 1 a 30 nodos cada uno): un movimiento de 3 aristas que 2-opt y
    Or-opt no deshacen solos."""
    B, n = ruta.shape
    dev = ruta.device
    tope = max(2, min(n // 4, 30))
    l1 = torch.randint(1, tope + 1, (B, 1), device=dev, generator=g)
    l2 = torch.randint(1, tope + 1, (B, 1), device=dev, generator=g)
    inicio = torch.randint(0, n, (B, 1), device=dev, generator=g)
    idx = torch.arange(n, device=dev)[None]
    t = ruta.gather(1, (idx + inicio) % n)
    fuente = torch.where(idx < l2, idx + l1, torch.where(idx < l1 + l2, idx - l2, idx))
    return t.gather(1, fuente)


def ils(d, iteraciones, ruta=None, semilla=0):
    """Búsqueda local iterada por lotes: perturbar, mejorar con 2-opt + Or-opt y quedarse con lo mejor.
    Es la mejor cota conocida cuando no hay un solver exacto (n > 20)."""
    g = torch.Generator(device=d.device).manual_seed(semilla)
    ruta = busqueda_local(d, vecino_mas_cercano(d) if ruta is None else ruta)
    largo = longitud(d, ruta)
    for _ in range(iteraciones):
        candidata = busqueda_local(d, perturbar(ruta, g))
        l = longitud(d, candidata)
        mejor = l < largo - EPS
        ruta, largo = torch.where(mejor[:, None], candidata, ruta), torch.where(mejor, l, largo)
    return ruta
