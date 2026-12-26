"""Graph generation, hotspot injection and CSR (Compressed Sparse Row) packing.

CSR layout for an undirected graph with n vertices:
    offsets : int64[n + 1]   neighbours of v live in edges[offsets[v] : offsets[v + 1]]
    edges   : int64[2m]      every undirected edge is stored in both directions
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np


@dataclass
class CSRGraph:
    offsets: np.ndarray
    edges: np.ndarray
    name: str = "graph"

    @property
    def n(self) -> int:
        return len(self.offsets) - 1

    @property
    def m(self) -> int:
        """Number of stored (directed) edge slots = 2 x undirected edges."""
        return len(self.edges)

    @property
    def degrees(self) -> np.ndarray:
        return np.diff(self.offsets)

    def neighbors(self, v: int) -> np.ndarray:
        return self.edges[self.offsets[v]:self.offsets[v + 1]]

    def __repr__(self) -> str:
        d = self.degrees
        return (f"CSRGraph(name={self.name!r}, n={self.n}, edge_slots={self.m}, "
                f"max_deg={int(d.max())}, mean_deg={d.mean():.2f})")


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #
def generate_graph(kind: str = "ba", n: int = 20_000, seed: int = 42, **kw) -> nx.Graph:
    """Create a synthetic graph.

    kind:
      "ba"         Barabasi-Albert scale-free graph (skewed degrees, natural hubs). kw: m (default 4)
      "plc"        Powerlaw-cluster graph (scale-free + triangles).             kw: m (4), p (0.1)
      "community"  Planted communities (dense blocks, sparse between).         kw: groups (10), p_in, p_out
      "er"         Erdos-Renyi random graph (near-uniform degrees, control).   kw: avg_deg (8)
    """
    kind = kind.lower()
    if kind == "ba":
        return nx.barabasi_albert_graph(n, kw.get("m", 4), seed=seed)
    if kind == "plc":
        return nx.powerlaw_cluster_graph(n, kw.get("m", 4), kw.get("p", 0.1), seed=seed)
    if kind == "community":
        groups = kw.get("groups", 10)
        size = n // groups
        p_in = kw.get("p_in", min(1.0, 16 / size))
        p_out = kw.get("p_out", 2 / n)
        return nx.planted_partition_graph(groups, size, p_in, p_out, seed=seed)
    if kind == "er":
        avg = kw.get("avg_deg", 8)
        return nx.fast_gnp_random_graph(n, avg / (n - 1), seed=seed)
    raise ValueError(f"unknown graph kind: {kind}")


def inject_hotspot(G: nx.Graph, hub_count: int = 5, extra_edges: int = 2_000,
                   mode: str = "hub", region_start: float = 0.5,
                   seed: int = 7) -> nx.Graph:
    """Return a copy of G with a deliberate workload hotspot.

    mode="hub":     pick `hub_count` consecutive vertex IDs starting at `region_start`
                    (fraction of n) and connect each to `extra_edges` random vertices.
                    Consecutive IDs matter: a static partitioner that splits by vertex
                    range will hand *all* hubs to the same worker.
    mode="cluster": make a dense clique-like cluster from `hub_count` consecutive
                    vertices plus `extra_edges` random intra-cluster edges.
    """
    H = G.copy()
    rng = np.random.default_rng(seed)
    n = H.number_of_nodes()
    start = int(region_start * n)
    start = max(0, min(start, n - hub_count))
    hubs = np.arange(start, start + hub_count)

    if mode == "hub":
        for h in hubs:
            targets = rng.choice(n, size=min(extra_edges, n - 1), replace=False)
            H.add_edges_from((int(h), int(t)) for t in targets if t != h)
    elif mode == "cluster":
        size = max(hub_count, 2)
        block = np.arange(start, min(start + size * 20, n))  # cluster region
        a = rng.choice(block, size=extra_edges)
        b = rng.choice(block, size=extra_edges)
        H.add_edges_from((int(x), int(y)) for x, y in zip(a, b) if x != y)
    else:
        raise ValueError(f"unknown hotspot mode: {mode}")
    H.graph["hotspot"] = dict(mode=mode, hubs=hubs.tolist(), extra_edges=extra_edges)
    return H


# --------------------------------------------------------------------------- #
# CSR conversion
# --------------------------------------------------------------------------- #
def to_csr(G: nx.Graph, name: str = "graph") -> CSRGraph:
    """Convert an undirected NetworkX graph with nodes 0..n-1 into CSR arrays."""
    n = G.number_of_nodes()
    if set(G.nodes()) != set(range(n)):
        G = nx.convert_node_labels_to_integers(G, ordering="sorted")
    e = np.asarray(G.edges(), dtype=np.int64).reshape(-1, 2)
    e = e[e[:, 0] != e[:, 1]]                       # drop self loops
    src = np.concatenate([e[:, 0], e[:, 1]])        # symmetrise
    dst = np.concatenate([e[:, 1], e[:, 0]])
    order = np.lexsort((dst, src))                  # sort by src, then dst
    src, dst = src[order], dst[order]
    if len(src):                                    # remove duplicate edges
        keep = np.ones(len(src), dtype=bool)
        keep[1:] = (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])
        src, dst = src[keep], dst[keep]
    counts = np.bincount(src, minlength=n)
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=offsets[1:])
    return CSRGraph(offsets=offsets, edges=dst.astype(np.int64), name=name)


def degree_summary(g: CSRGraph) -> dict:
    d = g.degrees
    top1 = max(1, g.n // 100)
    share = np.sort(d)[::-1][:top1].sum() / max(1, d.sum())
    return dict(n=g.n, edge_slots=g.m, min_deg=int(d.min()), max_deg=int(d.max()),
                mean_deg=float(d.mean()), top1pct_edge_share=float(share))
