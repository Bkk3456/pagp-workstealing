"""Sequential reference implementations (the correctness oracle)."""
from __future__ import annotations

from collections import deque

import numpy as np

from .csr import CSRGraph


def bfs_sequential(g: CSRGraph, source: int = 0) -> np.ndarray:
    """Classic queue-based BFS. Returns dist[v] (hops from source), -1 if unreachable."""
    dist = np.full(g.n, -1, dtype=np.int64)
    dist[source] = 0
    off, edges = g.offsets, g.edges
    q = deque([source])
    while q:
        u = q.popleft()
        du = dist[u] + 1
        for v in edges[off[u]:off[u + 1]]:
            if dist[v] == -1:
                dist[v] = du
                q.append(v)
    return dist


def pagerank_sequential(g: CSRGraph, damping: float = 0.85, iters: int = 50,
                        tol: float = 0.0) -> np.ndarray:
    """Pull-based power-iteration PageRank on an undirected graph.

    new[v] = (1-d)/n + d * ( sum_{u in N(v)} pr[u]/deg[u]  +  dangling_mass / n )
    Runs exactly `iters` iterations unless tol > 0 and the L1 change drops below tol.
    """
    n = g.n
    deg = g.degrees.astype(np.float64)
    dangling = deg == 0
    safe_deg = np.where(dangling, 1.0, deg)
    pr = np.full(n, 1.0 / n)
    src = np.repeat(np.arange(n), g.degrees)          # owner vertex of each edge slot
    for _ in range(iters):
        contrib = pr / safe_deg
        contrib[dangling] = 0.0
        sums = np.bincount(src, weights=contrib[g.edges], minlength=n)
        new = (1 - damping) / n + damping * (sums + pr[dangling].sum() / n)
        delta = np.abs(new - pr).sum()
        pr = new
        if tol > 0 and delta < tol:
            break
    return pr
