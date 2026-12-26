# PAGP Work-Stealing

A Python project for exploring work-stealing schedulers and their impact on graph-processing workloads. It includes graph algorithms, a scheduler simulator, benchmark scripts, result visualizations, and a browser-based frontend.

## Features

- Graph data structures and sequential and parallel algorithm implementations
- Work-stealing scheduler and simulation components
- BFS and PageRank benchmark results
- Worker-count and workload-imbalance experiments
- A real-CPU benchmark script
- A Jupyter notebook for running the project in Google Colab

## Project structure

```text
graph_engine/   Graph structures, algorithms, scheduler, simulator, and visualization
experiments/    Benchmark scripts
tests/          Correctness tests
frontend/       Browser-based interface
notebooks/      Colab notebook
results/        Benchmark data, summaries, and plots
scripts/        Local setup scripts
```

## Requirements

- Python
- Packages listed in `requirements.txt`

## Setup

From the project root, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

On Windows, the local setup script is also available:

```powershell
.\scripts\setup_local.ps1
```

On macOS or Linux:

```bash
bash scripts/setup_local.sh
```

## Run tests

```bash
python -m pytest tests
```

## Run benchmarks

Run the benchmark suite from the project root:

```bash
python experiments/run_benchmarks.py
```

To run the real-CPU benchmark:

```bash
python experiments/real_cpu_bench.py
```

Benchmark outputs, including CSV files and plots, are stored in `results/`.

## Frontend

Open `frontend/index.html` in a browser to view the frontend.

## Notebook

The notebook in `notebooks/` can be opened in Jupyter or Google Colab.

## Results

The `results/` directory contains benchmark summaries, CSV data, and visualizations for worker loads, steals, speedups, and workload imbalance.
```
