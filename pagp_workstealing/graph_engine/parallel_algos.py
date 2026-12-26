"""Parallel BFS and PageRank built on the work-stealing scheduler.

Both algorithms are bulk-synchronous: each BFS level / PageRank iteration is one
superstep. Workers write only to private accumulators; the main thread merges
them after the superstep barrier, so no locks are needed on graph data.
"""
from __future__ import annotations

import time
from typing import List, Tuple

import numpy as np

from .csr import CSRGraph
from .scheduler import SuperstepStats, WorkStealingScheduler, block_ranges


def _make_scheduler(P, stealing, grain, victim, seed, record_timeline, emulate_us_per_edge=0.0):
    return WorkStealingScheduler(num_workers=P, stealing=stealing, grain=grain,
                                 victim=victim, seed=seed, record_timeline=record_timeline,
                                 emulate_us_per_edge=emulate_us_per_edge)


# --------------------------------------------------------------------------- #
# BFS
# --------------------------------------------------------------------------- #
def bfs_parallel(g: CSRGraph, source: int = 0, num_workers: int = 4, stealing: bool = True,
                 grain: int = 512, victim: str = "random", seed: int = 0,
                 record_timeline: bool = True, emulate_us_per_edge: float = 0.0
                 ) -> Tuple[np.ndarray, List[SuperstepStats], float]:
    """Level-synchronous BFS. Returns (dist, per-level stats, total wall time)."""
    sched = _make_scheduler(num_workers, stealing, grain, victim, seed, record_timeline,
                            emulate_us_per_edge)
    off, edges, deg = g.offsets, g.edges, g.degrees
    dist = np.full(g.n, -1, dtype=np.int64)
    dist[source] = 0
    frontier = np.array([source], dtype=np.int64)
    level = 0
    all_stats: List[SuperstepStats] = []
    t0 = time.perf_counter()

    while len(frontier):
        cum = np.zeros(len(frontier) + 1, dtype=np.int64)
        np.cumsum(deg[frontier], out=cum[1:])
        if cum[-1] == 0:
            break
        f_local, cum_local = frontier, cum

        def task_fn(lo, hi, local, f=f_local, c=cum_local):
            ks = np.arange(lo, hi, dtype=np.int64)
            idx = np.searchsorted(c, ks, side="right") - 1      # which frontier vertex
            nbrs = edges[off[f[idx]] + (ks - c[idx])]
            local.append(nbrs[dist[nbrs] == -1])                 # dist is read-only this level

        ranges = block_ranges(cum, len(frontier), num_workers)
        locals_, st = sched.run_superstep(ranges, task_fn)
        all_stats.append(st)

        parts = [a for loc in locals_ for a in loc if len(a)]
        if not parts:
            break
        cand = np.unique(np.concatenate(parts))                  # dedupe across workers
        cand = cand[dist[cand] == -1]
        level += 1
        dist[cand] = level
        frontier = cand
    return dist, all_stats, time.perf_counter() - t0


# --------------------------------------------------------------------------- #
# PageRank
# --------------------------------------------------------------------------- #
def pagerank_parallel(g: CSRGraph, damping: float = 0.85, iters: int = 50, num_workers: int = 4,
                      stealing: bool = True, grain: int = 2048, victim: str = "random",
                      seed: int = 0, record_timeline: bool = False,
                      emulate_us_per_edge: float = 0.0
                      ) -> Tuple[np.ndarray, List[SuperstepStats], float]:
    """Pull-based PageRank; one superstep per iteration. Same maths as pagerank_sequential."""
    sched = _make_scheduler(num_workers, stealing, grain, victim, seed, record_timeline,
                            emulate_us_per_edge)
    n, off, edges = g.n, g.offsets, g.edges
    deg = g.degrees.astype(np.float64)
    dangling = deg == 0
    safe_deg = np.where(dangling, 1.0, deg)
    pr = np.full(n, 1.0 / n)
    ranges = block_ranges(off, n, num_workers)    # static block of vertices -> edge ranges
    all_stats: List[SuperstepStats] = []
    t0 = time.perf_counter()

    for _ in range(iters):
        contrib = pr / safe_deg
        contrib[dangling] = 0.0

        def task_fn(lo, hi, acc, contrib=contrib):
            ks = np.arange(lo, hi, dtype=np.int64)
            src = np.searchsorted(off, ks, side="right") - 1    # owning vertex of each slot
            base = src[0]
            s = np.bincount(src - base, weights=contrib[edges[lo:hi]])
            acc[base:base + len(s)] += s                          # private accumulator

        accs, st = sched.run_superstep(ranges, task_fn, make_local=lambda w: np.zeros(n))
        all_stats.append(st)
        sums = np.sum(accs, axis=0)
        pr = (1 - damping) / n + damping * (sums + pr[dangling].sum() / n)
    return pr, all_stats, time.perf_counter() - t0
