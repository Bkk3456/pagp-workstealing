"""Real CPU speedup benchmark (no emulation, no plotting libraries).

Best run on a free-threaded Python build (3.13t / 3.14t) where the GIL is off and
threads use real cores. Needs only numpy + networkx.

    python -m experiments.real_cpu_bench                         # auto: 1..all cores
    python -m experiments.real_cpu_bench --nodes 100000 --algo pagerank --workers 1,2,4,8
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_engine import (bfs_parallel, bfs_sequential, generate_graph, inject_hotspot,  # noqa: E402
                          pagerank_parallel, pagerank_sequential, summarize_run, to_csr)


def gil_status() -> str:
    f = getattr(sys, "_is_gil_enabled", None)
    if f is None:
        return "GIL ON (standard build)"
    return "GIL OFF (free-threaded)" if not f() else "GIL ON (free-threaded build, GIL re-enabled)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, default=100_000)
    ap.add_argument("--hubs", type=int, default=8)
    ap.add_argument("--extra", type=int, default=10_000)
    ap.add_argument("--algo", default="pagerank", choices=["bfs", "pagerank"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--grain", type=int, default=8192)
    ap.add_argument("--workers", default="", help="comma list; default 1,2,4,.. up to cpu count")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="results/real_cpu_bench.csv")
    a = ap.parse_args()

    cores = os.cpu_count() or 2
    ps = ([int(x) for x in a.workers.split(",")] if a.workers
          else sorted({1, *[2 ** k for k in range(1, 8) if 2 ** k <= cores], cores}))
    print(f"Python {sys.version.split()[0]} | {gil_status()} | cores={cores}")

    G = inject_hotspot(generate_graph("ba", a.nodes, seed=42), a.hubs, a.extra)
    g = to_csr(G)
    print(g)
    ref = bfs_sequential(g, 0) if a.algo == "bfs" else pagerank_sequential(g, iters=a.iters)

    rows, base = [], None
    print(f"{'P':>3} {'mode':>9} {'best wall (s)':>14} {'speedup':>8} {'crit/ideal':>11} {'ok':>4}")
    for P in ps:
        for stealing in (False, True):
            best, s = float("inf"), None
            for _ in range(a.repeats):
                if a.algo == "bfs":
                    res, st, wall = bfs_parallel(g, 0, P, stealing, a.grain, record_timeline=False)
                    ok = bool(np.array_equal(res, ref))
                else:
                    res, st, wall = pagerank_parallel(g, iters=a.iters, num_workers=P,
                                                      stealing=stealing, grain=a.grain)
                    ok = bool(np.abs(res - ref).max() < 1e-10)
                if wall < best:
                    best, s = wall, summarize_run(st)
            if base is None:
                base = best
            mode = "stealing" if stealing else "static"
            rows.append(dict(P=P, mode=mode, wall=best, speedup=base / best,
                             crit_ratio=s["critical_path_ratio"], correct=ok, gil=gil_status()))
            print(f"{P:>3} {mode:>9} {best:>14.4f} {base / best:>8.2f} "
                  f"{s['critical_path_ratio']:>11.2f} {str(ok):>4}")

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()
