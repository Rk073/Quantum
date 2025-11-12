COMPARATIVE STUDY OF CLASSICAL AND QUANTUM METHODS FOR PORTFOLIO OPTIMIZATION

Overview
- Classical baselines: Markowitz mean–variance via SciPy (SLSQP) and CVXPy (OSQP).
- Discrete/QUBO mapping: budget cardinality + optional transaction-cost penalty; equal‑weight reporting for binary selections.
- Quantum-inspired: QAOA and Sampling‑VQE on Qiskit Aer (BackendEstimatorV2/BackendSamplerV2), with circuit depth, 2‑qubit gates, shots, and wall‑clock time recorded.
- Baselines for quality: EXACT_ENUM (exact subset for small n,B) and MIQP via CVXPy when GUROBI/CPLEX is available.

Windows 11 Requirements
- 64-bit Python 3.10–3.12 from python.org (ensure “Add Python to PATH”).
- PowerShell 7+ recommended (Windows Terminal is fine).
- Build tools are NOT required for the listed packages (prebuilt wheels provided). If you install extra solvers later, you may need Microsoft C++ Build Tools.
- Optional: VS Code + Python extension; Git.
- Optional: IBM Quantum account (only if you want to run on real hardware via `qiskit-ibm-runtime`, not needed for this repo’s Aer simulator).

Quickstart (PowerShell)
1) Create and activate a virtual environment
   - `python -m venv venv`
   - `.\venv\Scripts\Activate.ps1`
   - `python -m pip install --upgrade pip`

2) Install dependencies
   - `pip install -r requirements.txt`
   - Notes: Versions are pinned and validated for QAOA/VQE on Aer. Changing versions may require updating primitives or transpiler settings.

3) Single-run diagnostics (plots + per-run metrics)
   - `python src\main.py --tickers AAPL MSFT GOOGL AMZN NVDA META --budget 2 --outdir runs\baseline`
   - Options (selected):
     - `--risk-tradeoff` (classical alpha; default 1.0)
     - `--risk-factor-qubo` (QUBO tradeoff 0..1; default 0.5)
     - `--no-plot` (disable saving plots; metrics.csv is still written)
     - `--outdir` output folder (default `outputs`)
   - Output (in `runs\baseline`):
     - classical_weights.png, qaoa_selection.png, vqe_selection.png, methods_returns.png, methods_risks.png
     - metrics.csv (per-run numbers)

4) Batch benchmarking (multi‑seed, sizes, noise)
   - Example (sizes 4,6,8; noise 0 and 1%; 5 seeds):
     - `python src\main.py --tickers AAPL MSFT GOOGL AMZN NVDA META JPM BAC PEP KO ORCL INTC --benchmark --outdir runs\bench_phd --bench-seeds 5 --bench-sizes 4,6,8 --bench-noise 0.0,0.01`
   - Output: `runs\bench_phd\phd_benchmark.csv` with IS/OOS metrics, equal‑weight objective fval (consistent), approx_ratio (= (f − f_opt)/|f_opt|), depth, 2q gates, shots, time.

5) Report figures from the benchmark
   - Generate summary figures with error bands and heatmap:
     - `python scripts\plot_benchmark.py --csv runs\bench_phd\phd_benchmark.csv --outdir images`
   - Figures (in `images`):
     - approx_ratio_vs_n.png and approx_ratio_vs_n_err.png (QAOA/VQE quality vs assets)
     - sharpe_oos_vs_noise.png and sharpe_oos_vs_noise_err.png (robustness under noise)
     - depth_vs_n.png, gates2q_vs_n.png (resource scaling), time_vs_n.png (runtime scaling)
     - approx_ratio_heatmap.png (noise vs size), pareto_is_n{...}.png (return–risk scatter)

Notes on Comparison
- Classical solvers output fractional weights (sum to 1; no shorting in the default config).
- Discrete QUBO selects exactly `budget` assets (binary). For cross‑method fairness, all discrete methods (QAOA/VQE/EXACT/MIQP/heuristics) are evaluated via the induced equal‑weight portfolio objective.
- Approximation quality is reported as a normalized gap to the discrete baseline: `(f − f_opt)/|f_opt|` (0 = optimal).
- Shots for quantum rows are recorded (e.g., 2048 by default in benchmarking) to enable sampling‑cost analysis.

Project Structure
- `src/portfolio/data.py` — fetch Yahoo data or generate synthetic; compute μ and Σ.
- `src/portfolio/classical.py` — SLSQP and CVXPy (OSQP) mean–variance solvers.
- `src/portfolio/quantum.py` — QUBO mapping + QAOA and VQE (EstimatorV2/SamplerV2), equal‑weight objective reporting, depth/gates logging.
- `src/portfolio/miqp.py` — EXACT_ENUM and MIQP (when GUROBI/CPLEX available) for discrete baselines.
- `src/portfolio/plotting.py` — per‑run charts (weights, selections, returns/risks).
- `scripts/plot_benchmark.py` — summary figures (error bands, heatmap, Pareto) from a benchmark CSV.
- `src/main.py` — CLI, benchmarking (sizes, noise, seeds), CSV writer.

Troubleshooting
- If Yahoo Finance blocks or you are offline, the program falls back to synthetic data automatically.
- If PowerShell blocks script activation: run PowerShell as Administrator and `Set-ExecutionPolicy RemoteSigned -Scope CurrentUser` once.
- If you later add packages that need compilation on Windows, install “Microsoft C++ Build Tools” (Visual Studio Build Tools) and retry `pip install`.
- If summary plots look empty or identical for QAOA/VQE, ensure your benchmark CSV contains multiple sizes, multiple noise levels, and multiple seeds.
- If MIQP rows are missing, check `python -c "import cvxpy as cp; print(cp.installed_solvers())"` for `GUROBI`/`CPLEX`; otherwise EXACT_ENUM is used for small n only.

Optional: Real Hardware / IBM Runtime
- This repo uses Aer simulator. To run on IBM backends, `pip install qiskit-ibm-runtime`, save your account (`IBMRuntimeService.save_account()`), and replace the `BackendEstimatorV2/BackendSamplerV2` with runtime counterparts.

References
- Qiskit Optimization tutorials: portfolio QUBO mapping and MinimumEigenOptimizer examples.
- Sakuler et al., Brandhofer et al., and related benchmarking studies (see project brief).
