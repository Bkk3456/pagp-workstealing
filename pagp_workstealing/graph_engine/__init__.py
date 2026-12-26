"""Dynamic Work-Stealing Parallel Graph Processing Engine (PAGP project)."""
from .csr import CSRGraph, generate_graph, inject_hotspot, to_csr, degree_summary
from .sequential import bfs_sequential, pagerank_sequential
from .scheduler import WorkStealingScheduler, SuperstepStats
from .parallel_algos import bfs_parallel, pagerank_parallel
from .simulator import simulate_bfs, simulate_pagerank
from .telemetry import load_metrics, summarize_run

__all__ = [
    "CSRGraph", "generate_graph", "inject_hotspot", "to_csr", "degree_summary",
    "bfs_sequential", "pagerank_sequential",
    "WorkStealingScheduler", "SuperstepStats",
    "bfs_parallel", "pagerank_parallel",
    "simulate_bfs", "simulate_pagerank",
    "load_metrics", "summarize_run",
]
