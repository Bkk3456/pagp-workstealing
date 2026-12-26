"""Benchmark sweeps: static vs work stealing, under rising hotspot strength and worker counts.

Run from the project root:
    python -m experiments.run_benchmarks --quick
    python -m experiments.run_benchmarks --nodes 50000 --workers 8 --algo both
Outputs (in --out, default results/):
    hotspot_sweep.csv, worker_sweep.csv, summary.txt and several .png charts
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_engine import (bfs_parallel, bfs_sequential, generate_graph, inject_hotspot,   # noqa: E402
                          pagerank_parallel, pagerank_sequential, simulate_bfs,
                          simulate_pagerank, summarize_run, to_csr, degree_summary)
from graph_engine import visualize as viz                                               # noqa: E402


def run_one(g, algo, P, stealing, grain, victim, pr_iters, source=0, emulate=0.0):
    if algo == "bfs":
        res, stats, wall = bfs_parallel(g, source, P, stealing, grain, victim,
                                        emulate_us_per_edge=emulate)
        sim = simulate_bfs(g, source, P, stealing, grain, victim=victim)
    else:
        res, stats, wall = pagerank_parallel(g, iters=pr_iters, num_workers=P, stealing=stealing,
                                             grain=grain, victim=victim,
                                             emulate_us_per_edge=emulate)
        sim = simulate_pagerank(g, P, stealing, grain, iters=pr_iters, victim=victim)
    s = summarize_run(stats)
    return res, stats, s, sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default="ba", choices=["ba", "plc", "community", "er"])
    ap.add_argument("--nodes", type=int, default=30_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--algo", default="both", choices=["bfs", "pagerank", "both"])
    ap.add_argument("--hubs", type=int, default=8)
    ap.add_argument("--hub-levels", default="0,1000,2000,4000,8000",
                    help="comma list of extra edges per hub")
    ap.add_argument("--worker-levels", default="1,2,4,8,16")
    ap.add_argument("--grain", type=int, default=512)
    ap.add_argument("--victim", default="random", choices=["random", "round_robin", "richest"])
    ap.add_argument("--pr-iters", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--emulate-us", type=float, default=1.0,
                    help="emulated work per edge in microseconds for the real-thread run "
                         "(0 = pure NumPy work, GIL-bound)")
    ap.add_argument("--quick", action="store_true", help="small sizes for a fast smoke run")
    a = ap.parse_args()

    if a.quick:
        a.nodes, a.hub_levels, a.worker_levels, a.pr_iters = 5_000, "0,1000,3000", "1,2,4,8", 5
    os.makedirs(a.out, exist_ok=True)
    algos = ["bfs", "pagerank"] if a.algo == "both" else [a.algo]
    hub_levels = [int(x) for x in a.hub_levels.split(",")]
    worker_levels = [int(x) for x in a.worker_levels.split(",")]

    print(f"[1/4] generating {a.graph} graph, n={a.nodes}")
    base = generate_graph(a.graph, a.nodes, seed=a.seed)

    # ---------------- hotspot sweep ---------------- #
    print("[2/4] hotspot sweep")
    rows = []
    graphs = {}
    for extra in hub_levels:
        G = inject_hotspot(base, a.hubs, extra, seed=a.seed) if extra else base
        g = to_csr(G, f"{a.graph}+hot{extra}")
        graphs[extra] = g
        ref_bfs = bfs_sequential(g, 0)
        ref_pr = pagerank_sequential(g, iters=a.pr_iters)
        for algo in algos:
            for stealing in (False, True):
                res, stats, s, sim = run_one(g, algo, a.workers, stealing, a.grain, a.victim,
                                             a.pr_iters, emulate=a.emulate_us)
                emu_t1 = s["total_edges"] * a.emulate_us * 1e-6
                ok = (np.array_equal(res, ref_bfs) if algo == "bfs"
                      else bool(np.abs(res - ref_pr).max() < 1e-10))
                rows.append(dict(algo=algo, extra_edges=extra, mode=s["mode"], workers=a.workers,
                                 correct=ok, wall_time=s["wall_time"],
                                 real_speedup=(emu_t1 / s["wall_time"]) if a.emulate_us else np.nan,
                                 load_imbalance=s["load_imbalance"], load_cov=s["load_cov"],
                                 critical_path_ratio=s["critical_path_ratio"],
                                 steals=int(s["steals_per_worker"].sum()),
                                 steal_attempts=int(s["steal_attempts_per_worker"].sum()),
                                 sim_speedup=sim["speedup"], sim_efficiency=sim["efficiency"],
                                 sim_idle_fraction=sim["idle_fraction"],
                                 max_deg=int(g.degrees.max())))
                print(f"   {algo:8s} hot={extra:5d} {s['mode']:8s} correct={ok} "
                      f"crit/ideal={s['critical_path_ratio']:.2f} wall={s['wall_time']:.3f}s "
                      f"sim_speedup={sim['speedup']:.2f}")
    hot = pd.DataFrame(rows)
    hot.to_csv(os.path.join(a.out, "hotspot_sweep.csv"), index=False)

    # ---------------- worker sweep (simulated, hottest graph) ---------------- #
    print("[3/4] worker sweep (simulated)")
    g_hot = graphs[max(hub_levels)]
    wrows = []
    for algo in algos:
        for P in worker_levels:
            for stealing in (False, True):
                sim = (simulate_bfs(g_hot, 0, P, stealing, a.grain, victim=a.victim) if algo == "bfs"
                       else simulate_pagerank(g_hot, P, stealing, a.grain, iters=a.pr_iters,
                                              victim=a.victim))
                wrows.append(dict(algo=algo, workers=P, mode="stealing" if stealing else "static",
                                  sim_speedup=sim["speedup"], sim_efficiency=sim["efficiency"],
                                  steals=sim["total_steals"]))
    ws = pd.DataFrame(wrows)
    ws.to_csv(os.path.join(a.out, "worker_sweep.csv"), index=False)

    # ---------------- charts ---------------- #
    print("[4/4] charts")
    for algo in algos:
        d = hot[hot.algo == algo]
        viz.plot_hotspot_sweep(d, "sim_speedup", f"Simulated speedup (P={a.workers})",
                               f"{algo.upper()}: hotspot impact on speedup",
                               os.path.join(a.out, f"{algo}_hotspot_speedup.png"))
        viz.plot_hotspot_sweep(d, "critical_path_ratio", "Critical-path / ideal (1.0 = perfect)",
                               f"{algo.upper()}: load imbalance vs hotspot (real threads)",
                               os.path.join(a.out, f"{algo}_hotspot_imbalance.png"))
        if a.emulate_us:
            viz.plot_hotspot_sweep(d, "real_speedup", f"Measured speedup, real threads (P={a.workers})",
                                   f"{algo.upper()}: real-thread speedup (emulated work)",
                                   os.path.join(a.out, f"{algo}_hotspot_real_speedup.png"))
        viz.plot_speedup_vs_workers(ws[ws.algo == algo],
                                    f"{algo.upper()}: simulated speedup vs workers (hottest graph)",
                                    os.path.join(a.out, f"{algo}_speedup_vs_workers.png"))
        _, _, s_st, _ = run_one(g_hot, algo, a.workers, False, a.grain, a.victim, a.pr_iters,
                                emulate=a.emulate_us)
        _, stats_ws, s_ws, _ = run_one(g_hot, algo, a.workers, True, a.grain, a.victim, a.pr_iters,
                                       emulate=a.emulate_us)
        viz.plot_worker_loads(s_st["edges_per_worker"], s_ws["edges_per_worker"],
                              f"{algo.upper()}: edges per worker (hottest graph)",
                              os.path.join(a.out, f"{algo}_worker_loads.png"))
        viz.plot_steal_summary(s_ws, f"{algo.upper()}: steal activity",
                               os.path.join(a.out, f"{algo}_steals.png"))
    viz.plot_degree_distribution(g_hot.degrees, path=os.path.join(a.out, "degree_distribution.png"))

    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(f"graph summary (hottest): {degree_summary(g_hot)}\n\n")
        f.write(hot.to_string(index=False) + "\n\n" + ws.to_string(index=False) + "\n")
    print(f"done -> {os.path.abspath(a.out)}")
    if not hot["correct"].all():
        print("WARNING: some parallel results did not match the sequential reference")
        sys.exit(1)


if __name__ == "__main__":
    main()
