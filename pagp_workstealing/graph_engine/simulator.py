"""Deterministic virtual-time simulator of the same scheduling policies.

Why it exists: CPython threads share one Global Interpreter Lock and free Colab
gives only 2 vCPUs, so real wall-clock speedup cannot show what happens at
P = 8, 16, 32. The simulator replays the *exact same* initial mapping, split rule
and steal rule with a cost model and reports the makespan each policy would have:

    executing a task of k edges   = k * c_edge + c_task
    a successful steal            = c_steal (+ c_probe per empty victim probed)

Speedup is measured against T1 = cost of running every task on one worker.
"""
from __future__ import annotations

import heapq
import random
from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .csr import CSRGraph
from .scheduler import block_ranges
from .sequential import bfs_sequential


@dataclass
class CostModel:
    c_edge: float = 1.0
    c_task: float = 50.0
    c_steal: float = 200.0
    c_probe: float = 20.0


def simulate_superstep(ranges: Sequence[Tuple[int, int]], stealing: bool, grain: int,
                       cost: CostModel = CostModel(), victim: str = "random",
                       seed: int = 0) -> Dict:
    P = len(ranges)
    rng = random.Random(seed)
    dq = [deque() for _ in range(P)]
    for w, (lo, hi) in enumerate(ranges):
        if hi > lo:
            dq[w].append((lo, hi))
    busy = np.zeros(P)
    edges = np.zeros(P, dtype=np.int64)
    steals = np.zeros(P, dtype=np.int64)
    finish = np.zeros(P)
    inhand = [None] * P                                   # stolen task in transit (not stealable)
    events = [(0.0, w) for w in range(P)]
    heapq.heapify(events)

    while events:
        t, w = heapq.heappop(events)
        if inhand[w] is not None or dq[w]:
            if inhand[w] is not None:
                (lo, hi), inhand[w] = inhand[w], None
            else:
                lo, hi = dq[w].pop()                       # owner: bottom
            if stealing:
                while hi - lo > grain:                     # lazy binary split
                    mid = (lo + hi) // 2
                    dq[w].append((mid, hi))
                    hi = mid
            elif hi - lo > grain:                          # static: next chunk of own block
                dq[w].append((lo + grain, hi))
                hi = lo + grain
            c = (hi - lo) * cost.c_edge + cost.c_task
            busy[w] += c
            edges[w] += hi - lo
            heapq.heappush(events, (t + c, w))
            finish[w] = t + c
            continue
        if not stealing:
            continue
        others = [v for v in range(P) if v != w]
        if victim == "random":
            rng.shuffle(others)
        elif victim == "round_robin":
            others = [(w + k) % P for k in range(1, P)]
        else:
            others.sort(key=lambda v: -sum(b - a for a, b in dq[v]))
        probes = 0
        for v in others:
            if dq[v]:
                inhand[w] = dq[v].popleft()                # thief: top
                steals[w] += 1
                heapq.heappush(events, (t + cost.c_steal + probes * cost.c_probe, w))
                break
            probes += 1
        # else: every deque empty -> this worker is done for the superstep

    total = sum(hi - lo for lo, hi in ranges)
    n_tasks = sum(-(-(hi - lo) // grain) for lo, hi in ranges if hi > lo)
    t1 = total * cost.c_edge + n_tasks * cost.c_task
    return dict(makespan=float(finish.max()) if total else 0.0, t1=t1,
                busy=busy, edges=edges, steals=steals)


def _aggregate(steps: List[Dict], P: int) -> Dict:
    makespan = sum(s["makespan"] for s in steps)
    t1 = sum(s["t1"] for s in steps)
    edges = np.sum([s["edges"] for s in steps], axis=0) if steps else np.zeros(P)
    busy = np.sum([s["busy"] for s in steps], axis=0) if steps else np.zeros(P)
    steals = int(np.sum([s["steals"] for s in steps])) if steps else 0
    return dict(makespan=makespan, t1=t1, speedup=t1 / makespan if makespan else 0.0,
                efficiency=(t1 / makespan) / P if makespan else 0.0,
                edges_per_worker=edges, busy_per_worker=busy, total_steals=steals,
                idle_fraction=1 - busy.sum() / (P * makespan) if makespan else 0.0)


def simulate_bfs(g: CSRGraph, source: int, P: int, stealing: bool, grain: int = 512,
                 cost: CostModel = CostModel(), victim: str = "random", seed: int = 0) -> Dict:
    dist = bfs_sequential(g, source)
    deg = g.degrees
    steps = []
    for level in range(int(dist.max()) + 1):
        frontier = np.flatnonzero(dist == level)          # sorted, same as parallel BFS
        cum = np.zeros(len(frontier) + 1, dtype=np.int64)
        np.cumsum(deg[frontier], out=cum[1:])
        if cum[-1] == 0:
            continue
        steps.append(simulate_superstep(block_ranges(cum, len(frontier), P), stealing,
                                        grain, cost, victim, seed + level))
    return _aggregate(steps, P)


def simulate_pagerank(g: CSRGraph, P: int, stealing: bool, grain: int = 2048, iters: int = 20,
                      cost: CostModel = CostModel(), victim: str = "random", seed: int = 0) -> Dict:
    ranges = block_ranges(g.offsets, g.n, P)
    steps = [simulate_superstep(ranges, stealing, grain, cost, victim, seed + i)
             for i in range(iters)]
    return _aggregate(steps, P)
