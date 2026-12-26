"""Load-balance metrics computed from scheduler telemetry."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from .scheduler import SuperstepStats


def load_metrics(work_per_worker: Sequence[float]) -> Dict[str, float]:
    """max/mean imbalance (1.0 = perfect), coefficient of variation, min, max."""
    a = np.asarray(work_per_worker, dtype=np.float64)
    mean = a.mean() if len(a) else 0.0
    return dict(min=float(a.min()), max=float(a.max()), mean=float(mean),
                std=float(a.std()), variance=float(a.var()),
                imbalance=float(a.max() / mean) if mean else 1.0,
                cov=float(a.std() / mean) if mean else 0.0)


def summarize_run(stats: List[SuperstepStats]) -> Dict:
    """Totals over all supersteps of one run."""
    P = len(stats[0].workers)
    edges = np.zeros(P, dtype=np.int64)
    stolen = np.zeros(P, dtype=np.int64)
    tasks = np.zeros(P, dtype=np.int64)
    steals = np.zeros(P, dtype=np.int64)
    attempts = np.zeros(P, dtype=np.int64)
    busy = np.zeros(P)
    # per-superstep bottleneck = worker with the most edges in that step
    critical = 0
    for st in stats:
        e = np.array(st.edges_per_worker)
        critical += int(e.max())
        for i, w in enumerate(st.workers):
            edges[i] += w.edges_processed
            stolen[i] += w.edges_stolen
            tasks[i] += w.tasks_executed
            steals[i] += w.steals_ok
            attempts[i] += w.steal_attempts
            busy[i] += w.busy_time
    wall = sum(st.wall_time for st in stats)
    total = int(edges.sum())
    return dict(
        mode=stats[0].mode, workers=P, supersteps=len(stats), wall_time=wall,
        edges_per_worker=edges, tasks_per_worker=tasks, steals_per_worker=steals,
        steal_attempts_per_worker=attempts, edges_stolen_per_worker=stolen,
        busy_per_worker=busy, total_edges=total,
        # sum over steps of (max edges on one worker) / (ideal = total/P)
        critical_path_ratio=critical / (total / P) if total else 1.0,
        **{f"load_{k}": v for k, v in load_metrics(edges).items()},
    )


def per_step_imbalance(stats: List[SuperstepStats]) -> List[float]:
    return [load_metrics(st.edges_per_worker)["imbalance"] for st in stats]
