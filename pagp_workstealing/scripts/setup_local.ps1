# One-shot local setup + run (Windows PowerShell). Run:  powershell -ExecutionPolicy Bypass -File scripts\setup_local.ps1
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

if (-not (Test-Path ".venv")) {
    Write-Host "== creating virtual environment (.venv)"
    py -3 -m venv .venv
}
& .\.venv\Scripts\Activate.ps1
Write-Host "== installing requirements"
python -m pip install --upgrade pip -q
python -m pip install -r requirements.txt -q

Write-Host "== 1/3 correctness tests"
python -m pytest -q tests

Write-Host "== 2/3 quick benchmark (results\)"
python -m experiments.run_benchmarks --quick

Write-Host "== 3/3 real CPU benchmark (results\real_cpu_bench.csv)"
python -m experiments.real_cpu_bench --nodes 50000 --repeats 2

Write-Host ""
Write-Host "Done. Start the frontend with:"
Write-Host "  .\.venv\Scripts\Activate.ps1; python -m http.server 8000"
Write-Host "  then open http://localhost:8000/frontend/"
