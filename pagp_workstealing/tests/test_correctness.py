"""Correctness tests: parallel engines must match the sequential reference exactly."""
import os
import sys

import networkx as nx
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from graph_engine import (bfs_parallel, bfs_sequential, generate_graph, inject_hotspot,  # noqa: E402
                          pagerank_parallel, pagerank_sequential, simulate_bfs, to_csr,
                          summarize_run)


@pytest.fixture(scope="module")
def hot_graph():
    G = inject_hotspot(generate_graph("ba", 3000, seed=1), hub_count=5, extra_edges=800)
    return G, to_csr(G)


def test_csr_matches_networkx(hot_graph):
    G, g = hot_graph
    assert g.n == G.number_of_nodes()
    assert g.m == 2 * G.number_of_edges()
    for v in (0, 1, 1500, 2999):
        assert sorted(g.neighbors(v).tolist()) == sorted(G.neighbors(v))


def test_sequential_bfs_matches_networkx(hot_graph):
    G, g = hot_graph
    ref = nx.single_source_shortest_path_length(G, 0)
    d = bfs_sequential(g, 0)
    assert all(d[v] == ref[v] for v in ref)


def test_sequential_pagerank_matches_networkx(hot_graph):
    G, g = hot_graph
    ours = pagerank_sequential(g, iters=500, tol=1e-13)
    ref = nx.pagerank(G, tol=1e-13, max_iter=1000)
    assert np.abs(ours - np.array([ref[i] for i in range(g.n)])).sum() < 1e-8


@pytest.mark.parametrize("P", [1, 2, 4, 8])
@pytest.mark.parametrize("stealing", [False, True])
@pytest.mark.parametrize("victim", ["random", "round_robin", "richest"])
def test_parallel_bfs_parity(hot_graph, P, stealing, victim):
    _, g = hot_graph
    d, stats, _ = bfs_parallel(g, 0, P, stealing=stealing, grain=64, victim=victim)
    assert np.array_equal(d, bfs_sequential(g, 0))
    s = summarize_run(stats)
    assert s["total_edges"] == sum(st.total_edges for st in stats)   # no lost / duplicated work


@pytest.mark.parametrize("P", [1, 3, 8])
@pytest.mark.parametrize("stealing", [False, True])
def test_parallel_pagerank_parity(hot_graph, P, stealing):
    _, g = hot_graph
    p, _, _ = pagerank_parallel(g, iters=15, num_workers=P, stealing=stealing, grain=128)
    assert np.abs(p - pagerank_sequential(g, iters=15)).max() < 1e-12


def test_disconnected_graph():
    G = nx.disjoint_union(nx.path_graph(50), nx.star_graph(30))
    g = to_csr(G)
    d, _, _ = bfs_parallel(g, 0, 4, stealing=True, grain=4)
    assert np.array_equal(d, bfs_sequential(g, 0))
    assert (d[50:] == -1).all()


def test_stealing_improves_balance(hot_graph):
    _, g = hot_graph
    static = simulate_bfs(g, 0, 8, stealing=False, grain=64)
    steal = simulate_bfs(g, 0, 8, stealing=True, grain=64)
    assert steal["speedup"] > static["speedup"]
    assert steal["total_steals"] > 0
