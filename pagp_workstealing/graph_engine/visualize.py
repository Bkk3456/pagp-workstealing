"""Matplotlib charts for the report / Colab notebook."""
from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np

from .scheduler import SuperstepStats

STATIC = "#eb6834"      # orange  = static partitioning
STEAL = "#2a78d6"       # blue    = work stealing
STOLEN = "#1baf7a"      # aqua    = task that was stolen
MUTED = "#898781"
GRID = "#e4e3df"


def _style(ax, title: str, xlabel: str = "", ylabel: str = ""):
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)


def _save(fig, path: Optional[str]):
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


def plot_worker_loads(static_edges, steal_edges, title="Edges processed per worker",
                      path: Optional[str] = None):
    """Grouped bars: static vs work-stealing load on each worker, with the ideal line."""
    static_edges, steal_edges = np.asarray(static_edges), np.asarray(steal_edges)
    P = len(static_edges)
    x = np.arange(P)
    w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w / 2 - 0.01, static_edges, w, color=STATIC, label="Static partitioning")
    ax.bar(x + w / 2 + 0.01, steal_edges, w, color=STEAL, label="Work stealing")
    ideal = static_edges.sum() / P
    ax.axhline(ideal, color=MUTED, linestyle="--", linewidth=1.2)
    ax.text(P - 0.5, ideal, " ideal", va="bottom", ha="right", color=MUTED, fontsize=9)
    ax.set_xticks(x, [f"W{i}" for i in x])
    _style(ax, title, "Worker", "Edges processed")
    ax.legend(frameon=False, loc="upper right")
    return _save(fig, path)


def plot_timeline(step: SuperstepStats, title: str = "Worker timeline (one superstep)",
                  path: Optional[str] = None):
    """Gantt chart: each bar is one executed task; stolen work is highlighted."""
    P = len(step.workers)
    fig, ax = plt.subplots(figsize=(9, 0.5 * P + 1.5))
    for i, w in enumerate(step.workers):
        own = [(a * 1e3, (b - a) * 1e3) for a, b, s in w.timeline if not s]
        stl = [(a * 1e3, (b - a) * 1e3) for a, b, s in w.timeline if s]
        ax.broken_barh(own, (i - 0.35, 0.7), color=STEAL)
        ax.broken_barh(stl, (i - 0.35, 0.7), color=STOLEN)
    ax.set_yticks(range(P), [f"W{i}" for i in range(P)])
    ax.invert_yaxis()
    _style(ax, title, "Time (ms)", "")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=STEAL, label="own task"), Patch(color=STOLEN, label="stolen task")],
              frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    return _save(fig, path)


def plot_hotspot_sweep(df, metric: str = "sim_speedup", ylabel: str = "Simulated speedup",
                       title: str = "Hotspot impact", path: Optional[str] = None):
    """Lines: metric vs hotspot strength for static and stealing. df from run_benchmarks."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for mode, color, label in (("static", STATIC, "Static"), ("stealing", STEAL, "Work stealing")):
        d = df[df["mode"] == mode].sort_values("extra_edges")
        ax.plot(d["extra_edges"], d[metric], color=color, linewidth=2, marker="o", markersize=7,
                label=label)
        ax.annotate(label, (d["extra_edges"].iloc[-1], d[metric].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center", color="#52514e")
    _style(ax, title, "Extra edges per hub (hotspot strength)", ylabel)
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_speedup_vs_workers(df, title: str = "Simulated speedup vs workers",
                            path: Optional[str] = None):
    fig, ax = plt.subplots(figsize=(7, 4))
    ps = sorted(df["workers"].unique())
    ax.plot(ps, ps, color=MUTED, linestyle="--", linewidth=1.2, label="Ideal (linear)")
    for mode, color, label in (("static", STATIC, "Static"), ("stealing", STEAL, "Work stealing")):
        d = df[df["mode"] == mode].sort_values("workers")
        ax.plot(d["workers"], d["sim_speedup"], color=color, linewidth=2, marker="o",
                markersize=7, label=label)
    ax.set_xticks(ps)
    _style(ax, title, "Workers (P)", "Speedup")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_degree_distribution(degrees, title="Degree distribution (log-log)",
                             path: Optional[str] = None):
    d = np.asarray(degrees)
    vals, counts = np.unique(d[d > 0], return_counts=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(vals, counts, "o", color=STEAL, markersize=4)
    _style(ax, title, "Degree", "Number of vertices")
    return _save(fig, path)


def plot_steal_summary(summary: Dict, title="Steal activity per worker",
                       path: Optional[str] = None):
    P = summary["workers"]
    x = np.arange(P)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.bar(x - 0.2, summary["steal_attempts_per_worker"], 0.38, color=MUTED, label="Steal attempts")
    ax.bar(x + 0.2, summary["steals_per_worker"], 0.38, color=STEAL, label="Successful steals")
    ax.set_xticks(x, [f"W{i}" for i in x])
    _style(ax, title, "Worker", "Count")
    ax.legend(frameon=False)
    return _save(fig, path)
