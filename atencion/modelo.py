"""Red de atención para rutas (Kool, van Hoof y Welling, 2019), para TSP y para VRP con capacidad (CVRP).

Codificador: capas de atención multi-cabeza sobre todos los puntos (el grafo completo).
Decodificador: arma la ruta paso a paso. Con el contexto (grafo, primer nodo y nodo actual; en el CVRP, nodo actual y
capacidad restante) hace una consulta de atención sobre los nodos aún posibles y apunta al siguiente con una
distribución de probabilidad (logits recortados con C·tanh, C = 10). Los nodos ya visitados (y, en el CVRP, los que
no caben en la capacidad restante) quedan enmascarados.

Se pueden armar K rutas por instancia a la vez (K muestras): se usan para la línea base de REINFORCE
(la media de las K muestras) y para decodificar con "mejor de K".
"""
import math

import torch
import torch.nn.functional as F
from torch import nn

INF = float("inf")


class ModeloAtencion(nn.Module):
    def __init__(self, problema="tsp", d=128, capas=3, cabezas=8, ff=512, recorte=10.0, extra=0):
        super().__init__()
        if problema not in ("tsp", "cvrp"):
            raise ValueError("el problema es 'tsp' o 'cvrp'")
        self.problema, self.d, self.cabezas, self.recorte = problema, d, cabezas, recorte
        if extra and problema != "tsp":
            raise ValueError("los rasgos extra por nodo solo existen en el TSP")
        if problema == "tsp":
            self.entrada = nn.Linear(2 + extra, d)       # x, y y, si hay, `extra` rasgos por nodo (velocidad, peso del tiempo)
        else:
            self.entrada = nn.Linear(3, d)            # x, y y demanda entre capacidad de cada cliente
            self.entrada_deposito = nn.Linear(2, d)
        capa = nn.TransformerEncoderLayer(d, cabezas, ff, dropout=0.0, batch_first=True, norm_first=True)
        self.codificador = nn.TransformerEncoder(capa, capas, enable_nested_tensor=False)
        self.nodo_a_kv = nn.Linear(d, 3 * d, bias=False)      # llaves y valores del vistazo, llaves de la salida
        self.contexto = nn.Linear(3 * d if problema == "tsp" else 2 * d + 1, d, bias=False)
        self.salida_vistazo = nn.Linear(d, d, bias=False)

    def codificar(self, p, dem=None, rasgos=None):
        if self.problema == "tsp":
            return self.codificador(self.entrada(p if rasgos is None else torch.cat([p, rasgos], -1)))
        clientes = self.entrada(torch.cat([p[:, 1:], dem[:, 1:, None]], -1))
        return self.codificador(torch.cat([self.entrada_deposito(p[:, :1]), clientes], 1))

    def forward(self, p, dem=None, K=1, muestrear=True, g=None, rasgos=None):
        """Arma K rutas por instancia. p [B, n, 2] (en el CVRP el nodo 0 es el depósito) y dem [B, n] ya dividida
        entre la capacidad (el depósito pide 0); `rasgos` [B, n, extra] son rasgos por nodo del TSP con tiempo. Devuelve (rutas [B, K, pasos], largo [B, K], log-prob [B, K])."""
        B, n, _ = p.shape
        dev, d, H = p.device, self.d, self.cabezas
        dh = d // H
        h = self.codificar(p, dem, rasgos)
        grafo = h.mean(1)
        kg, vg, kl = self.nodo_a_kv(h).chunk(3, -1)
        kg = kg.view(B, n, H, dh).permute(0, 2, 1, 3)
        vg = vg.view(B, n, H, dh).permute(0, 2, 1, 3)
        kl = kl.transpose(1, 2)                                       # [B, d, n]
        tsp = self.problema == "tsp"
        b = torch.arange(B, device=dev)[:, None]
        actual = torch.zeros(B, K, dtype=torch.long, device=dev)
        visitado = torch.zeros(B, K, n, dtype=torch.bool, device=dev)
        if tsp:
            visitado[:, :, 0] = True
        restante = torch.ones(B, K, device=dev)
        largo = torch.zeros(B, K, device=dev)
        logp = torch.zeros(B, K, device=dev)
        rutas = [actual]
        for _ in range((n - 1) if tsp else 2 * n):
            h_actual = h[b, actual]                                    # [B, K, d]
            if tsp:
                ctx = torch.cat([grafo[:, None].expand(B, K, d), h[:, :1].expand(B, K, d), h_actual], -1)
                mascara, terminado = visitado, None
            else:
                ctx = torch.cat([grafo[:, None].expand(B, K, d), h_actual, restante[..., None]], -1)
                faltan = ~visitado[:, :, 1:].all(-1)                    # todavía falta algún cliente
                terminado = ~faltan & (actual == 0)                     # ya los atendió a todos y volvió
                if bool(terminado.all()):
                    break
                mascara = visitado | (dem[:, None, :] > restante[..., None] + 1e-6)   # visitado o no cabe
                mascara[:, :, 0] = (actual == 0) & faltan               # del depósito se sale a un cliente
            q = self.contexto(ctx).view(B, K, H, dh).permute(0, 2, 1, 3)              # [B, H, K, dh]
            compat = (q @ kg.transpose(-1, -2)) / math.sqrt(dh)                        # [B, H, K, n]
            compat = compat.masked_fill(mascara[:, None], -INF)
            vistazo = (torch.softmax(compat, -1) @ vg).permute(0, 2, 1, 3).reshape(B, K, d)
            logits = self.recorte * torch.tanh((self.salida_vistazo(vistazo) @ kl) / math.sqrt(d))
            lp = F.log_softmax(logits.masked_fill(mascara, -INF), -1)
            if muestrear:
                sig = torch.multinomial(lp.exp().view(B * K, n), 1, generator=g).view(B, K)
            else:
                sig = lp.argmax(-1)
            paso_lp = lp.gather(-1, sig[..., None])[..., 0]
            largo = largo + (p[b, actual] - p[b, sig]).norm(dim=-1)
            if terminado is not None:
                paso_lp = paso_lp.masked_fill(terminado, 0.0)           # lo que pasa después de terminar no cuenta
            logp = logp + paso_lp
            if tsp:
                visitado = visitado.scatter(2, sig[..., None], True)
            else:
                visitado = visitado.scatter(2, sig[..., None], True) & (torch.arange(n, device=dev) > 0)
                restante = torch.where(sig == 0, torch.ones_like(restante), restante - dem[b, sig])
            actual = sig
            rutas.append(actual)
        if tsp:
            largo = largo + (p[b, actual] - p[:, :1]).norm(dim=-1)
        return torch.stack(rutas, 2), largo, logp
