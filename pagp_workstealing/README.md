# Dynamic Work-Stealing Parallel Graph Processing Engine

PAGP (Parallel Architecture & GPU Programming) – Unit IV: decomposition, mapping, load balancing.
Runs on a Google Colab **CPU** runtime or any machine with Python 3.9+.

## Project structure

```
pagp_workstealing/
├── README.md
├── requirements.txt
├── graph_engine/                 # the engine (Python package)
│   ├── __init__.py               # public API
│   ├── csr.py                    # graph generators, inject_hotspot(), NetworkX -> CSR
│   ├── sequential.py             # sequential BFS + PageRank (correctness reference)
│   ├── scheduler.py              # WorkStealingScheduler: deques, splitting, stealing, termination
│   ├── parallel_algos.py         # bfs_parallel(), pagerank_parallel() on the scheduler
│   ├── simulator.py              # virtual-time simulator of the same policies (any P)
│   ├── telemetry.py              # imbalance, CoV, critical-path ratio, run summaries
│   └── visualize.py              # matplotlib charts
├── experiments/
│   ├── __init__.py
│   ├── run_benchmarks.py         # hotspot sweep + worker sweep -> CSV + PNG
│   └── real_cpu_bench.py         # real wall-clock speedup, 1..all cores (numpy + networkx only)
├── frontend/                     # browser UI (no build step, no framework)
│   ├── index.html
│   ├── style.css
│   └── app.js                    # graph gen + JS port of simulator.py + charts + CSV viewer
├── scripts/
│   ├── setup_local.sh            # one-shot venv + tests + benchmarks (Linux / WSL / macOS)
│   └── setup_local.ps1           # same for Windows PowerShell
├── tests/
│   └── test_correctness.py       # 35 pytest checks: parallel == sequential
├── notebooks/
│   └── PAGP_WorkStealing_Colab.ipynb   # the demo notebook
└── results/                      # created by the benchmark script
```

## Running in Google Colab (recommended)

1. Open https://colab.research.google.com → **File → Upload notebook** → pick
   `notebooks/PAGP_WorkStealing_Colab.ipynb`.
2. **Runtime → Change runtime type → CPU**.
3. **Runtime → Run all**. The first cell opens a file picker: upload `pagp_workstealing.zip`.
   It unzips into `/content/pagp_workstealing` and installs the requirements.
4. Every later cell runs on its own. Section 9 runs the test suite and the benchmark script
   and offers `results_bundle.zip` for download.

Running from a Colab code cell yourself (instead of using the notebook):

```python
from google.colab import files; files.upload()          # pick pagp_workstealing.zip
!unzip -q -o pagp_workstealing.zip -d /content
%cd /content/pagp_workstealing
!pip install -q -r requirements.txt
!python -m pytest -q tests
!python -m experiments.run_benchmarks --quick
!python -m experiments.run_benchmarks --nodes 50000 --workers 8 --algo both
```

## Running locally on your laptop (virtual environment)

One command: `bash scripts/setup_local.sh` (Linux / WSL / macOS) or
`powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1` (Windows).
Or step by step:

```bash
unzip pagp_workstealing.zip && cd pagp_workstealing
python3 -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q tests                                                   # 1. correctness
python -m experiments.run_benchmarks --quick                                # 2. smoke run (~20 s)
python -m experiments.run_benchmarks --nodes 50000 --workers 8 --algo both  # 3. full sweeps
python -m experiments.real_cpu_bench --nodes 100000                         # 4. real CPU speedup
python -m http.server 8000             # 5. frontend -> http://localhost:8000/frontend/
pip install notebook && jupyter notebook notebooks/PAGP_WorkStealing_Colab.ipynb   # optional
```

Run every command from the project root (the folder that contains `graph_engine/`).
Stop the web server with Ctrl+C.

### Optional: real multi-core speedup with free-threaded Python (no GIL)

Python 3.13t / 3.14t builds can switch the GIL off, so the worker threads run the NumPy work
on separate cores. The engine needs no code changes for this.

```bash
pip install uv                                   # or: https://docs.astral.sh/uv/
uv python install 3.13t
uv venv -p 3.13t .venv-ft
source .venv-ft/bin/activate                     # Windows: .\.venv-ft\Scripts\Activate.ps1
uv pip install numpy networkx pytest
python -m experiments.real_cpu_bench --nodes 100000      # prints "GIL OFF (free-threaded)"
```

Measured on a 2-core VM, PageRank on 50 000 nodes: static 1.24×, work stealing 1.8× (P = 2).
Expect a larger gap on an 8–16 core laptop. Use the normal `.venv` for plotting and the notebook.

## Frontend

`frontend/` is plain HTML/CSS/JS. Serve the project root (`python -m http.server 8000`) and open
`http://localhost:8000/frontend/`. You can also double-click `frontend/index.html`, but then
"Load from results/" is blocked by the browser; use "Open CSV files" instead.

* **Simulator** – build a graph and hotspot in the browser and run static vs stealing side by
  side. Two worker-lane traces with playback show each task, stolen work, and every steal
  (victim → thief arrow). Also shows deque backlog, per-worker load and a KPI comparison.
* **Sweeps** – hotspot strength and worker count sweeps (speedup, idle %, efficiency).
* **Python results** – loads `hotspot_sweep.csv`, `worker_sweep.csv`, `real_cpu_bench.csv`
  produced by the Python scripts and charts them.

### Benchmark options

| flag | default | meaning |
|---|---|---|
| `--graph` | `ba` | `ba` scale-free, `plc` power-law cluster, `community`, `er` uniform control |
| `--nodes` | 30000 | vertices |
| `--workers` | 8 | P for the hotspot sweep |
| `--algo` | `both` | `bfs`, `pagerank`, `both` |
| `--hubs` | 8 | number of injected hubs (consecutive IDs) |
| `--hub-levels` | `0,1000,2000,4000,8000` | extra edges per hub for each sweep point |
| `--worker-levels` | `1,2,4,8,16` | P values for the simulated scalability sweep |
| `--grain` | 512 | smallest task size in edges (no split below this) |
| `--victim` | `random` | `random`, `round_robin`, `richest` |
| `--emulate-us` | 1.0 | emulated µs of work per edge in real-thread runs (0 = pure NumPy) |
| `--quick` | off | small graph, fewer points |

## How the engine works

* **Work unit = edges, not vertices.** A frontier is laid out as one long range of "virtual
  edges" `[0, total)`. A task is a sub-range `(lo, hi)`, so a hub with 6000 edges can be cut
  into twelve 512-edge pieces.
* **Initial mapping (both modes):** split the frontier into P equal *vertex-count* blocks.
  This is the textbook static block mapping, and with skewed degrees it is unbalanced.
* **Static mode:** each worker processes only its block.
* **Work-stealing mode (Cilk-style):** each worker has a deque. The owner pops from the bottom
  and splits big tasks in half, pushing the right half back. Idle workers steal from the top of
  a victim's deque (oldest = biggest piece). Owner and thief use opposite ends.
* **Termination:** a shared `outstanding` counter (+1 per push, −1 per finished task). Idle
  workers keep trying to steal until it reaches 0.
* **No data races:** each worker writes into a private buffer. The main thread merges after each
  level/iteration (BSP superstep barrier).

## Three ways results are measured (be clear about this in the report)

1. **Real threads, pure NumPy work** – proves correctness and records real steal telemetry. Because
   of CPython's GIL only one thread runs Python at a time, so wall time does not speed up.
2. **Real threads, emulated work** (`emulate_us_per_edge > 0`) – each task also sleeps in
   proportion to its edge count. Sleeping releases the GIL, so threads truly overlap. This models
   a GIL-free kernel (C, Numba or GPU) and gives a real wall-clock speedup.
3. **Simulator** – replays the exact same mapping, split and steal rules in virtual time with
   costs (`c_edge=1, c_task=50, c_steal=200, c_probe=20`). Used for P = 16 and 32, since free
   Colab has only 2 vCPUs.

## Sample results (BA graph, 30 000 nodes, 8 hubs × 6000 extra edges)

| | static | work stealing |
|---|---|---|
| Real threads, emulated work, P=8: wall time | 0.122 s (3.5×) | 0.068 s (6.2×) |
| Critical path / ideal (1.0 = perfect) | 2.17 | 1.06 |
| Simulated speedup P=8 | 3.7× | 7.0× |
| Simulated speedup P=32 | 5.5× | 20.1× |

Your numbers will vary slightly with the machine and the random seed.
