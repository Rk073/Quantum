from __future__ import annotations

import argparse
import numpy as np
import os

from portfolio.data import get_returns_covariance
from portfolio.classical import markowitz_mean_variance, markowitz_cvxpy
from portfolio.quantum import portfolio_qubo_results
from portfolio.miqp import miqp_exact_subset, miqp_cvxpy_qubo, available_miqp_solver
from portfolio.evaluation import split_is_oos, sharpe_ratio, cvar
from portfolio.plotting import (
    plot_classical_weights,
    plot_binary_selection,
    plot_method_comparison,
    save_metrics_csv,
)


def run(tickers: list[str], budget: int, risk_tradeoff: float, risk_factor_qubo: float, do_plot: bool, outdir: str,
        oos_split: float, tx_cost_bps: float, shots: int | None, reps_qaoa: int, reps_vqe: int,
        spsa_iters: int, cobyla_iters: int, noise_depol: float):
    names, daily_returns, mu, cov = get_returns_covariance(tickers)
    n = len(names)

    print("Assets:", names)
    print("Expected returns (annualized):", np.round(mu, 4))
    print("--- Classical Mean-Variance (fractional weights) ---")
    classical = markowitz_mean_variance(mu, cov, risk_tradeoff=risk_tradeoff, allow_shorting=False)
    weights = classical["weights"]
    print("Success:", classical["success"], "| message:", classical.get("message", ""))
    print("Weights:", np.round(weights, 4))
    print("Sum weights:", float(weights.sum()))
    classical_ret = float(mu @ weights)
    classical_risk = float(weights @ cov @ weights)
    print("Portfolio return:", classical_ret)
    print("Portfolio risk (var):", classical_risk)

    # CVXPY convex program baseline
    cvx = markowitz_cvxpy(mu, cov, allow_shorting=False)
    w_cvx = cvx["weights"]
    print("CVXPy weights:", np.round(w_cvx, 4))

    # Quantum-inspired (binary selection with budget)
    print("\n--- Quantum QUBO (QAOA & VQE; equal-weight among selected) ---")
    budget = min(max(1, budget), n)
    costs = np.std(daily_returns, axis=0)  # proxy transaction costs
    tx_penalty = float(tx_cost_bps) / 1e4
    qres = portfolio_qubo_results(mu, cov, budget=budget, risk_factor=risk_factor_qubo, tx_costs=costs, tx_penalty=tx_penalty,
                                  reps_qaoa=reps_qaoa, maxiter_qaoa=spsa_iters, maxiter_vqe=cobyla_iters, shots=shots, noise_depol=noise_depol)

    method_metrics = {"Classical": {"return": classical_ret, "risk": classical_risk}}

    for label in ("qaoa", "vqe"):
        r = qres[label]
        if "error" in r:
            print(f"{label.upper()} error:", r["error"])
            print("-")
            continue
        sel = r["details"]["indices"]
        print(f"{label.upper()} selected indices:", sel)
        print("Selected assets:", [names[i] for i in sel])
        print("Equal-weight return:", round(r["details"]["return"], 6))
        print("Equal-weight risk (var):", round(r["details"]["risk"], 6))
        print("QUBO fval:", round(r["fval"], 6))
        print("binary x:", r["x"])
        print("-")

        # Collect metrics for reporting
        method_metrics[label.upper()] = {
            "return": float(r["details"]["return"]),
            "risk": float(r["details"]["risk"]),
            "fval": float(r.get("fval", float("nan"))),
            "x": list(r.get("x", [])),
            "depth": r.get("depth"),
            "shots": r.get("shots"),
        }
        if do_plot:
            plot_binary_selection(names, np.array(r["x"], dtype=int), label.upper(), os.path.join(outdir, f"{label.lower()}_selection.png"))

    if do_plot:
        os.makedirs(outdir, exist_ok=True)
        plot_classical_weights(names, weights, os.path.join(outdir, "classical_weights.png"))
        plot_method_comparison(method_metrics, os.path.join(outdir, "methods_returns.png"), os.path.join(outdir, "methods_risks.png"))
    # Always save metrics CSV for reports
    os.makedirs(outdir, exist_ok=True)
    save_metrics_csv(names, weights, method_metrics, os.path.join(outdir, "metrics.csv"))

    # Train/test metrics
    is_ret, oos_ret = split_is_oos(daily_returns, split=oos_split)
    # Classical
    sr_is = sharpe_ratio(is_ret, weights)
    sr_oos = sharpe_ratio(oos_ret, weights)
    cvar_oos = cvar(oos_ret, weights, alpha=0.95)
    print("Classical Sharpe (IS/OOS):", round(sr_is, 3), round(sr_oos, 3), "| OOS CVaR:", round(cvar_oos, 5))

    # MIQP solver if available, else exact (small n)
    miqp = None
    solver_name = available_miqp_solver()
    if solver_name:
        miqp = miqp_cvxpy_qubo(mu, cov, budget=budget, risk_factor=risk_factor_qubo, tx_costs=costs, tx_penalty=tx_penalty)
        if miqp is not None:
            print(f"MIQP solver used: {miqp.get('solver')} | status: {miqp.get('status')}")
    if miqp is None:
        miqp = miqp_exact_subset(mu, cov, budget=budget, tx_costs=costs, tx_penalty=tx_penalty, risk_factor=risk_factor_qubo, max_states=300000)
    if miqp is not None:
        # Approximation ratios for quantum methods wrt MIQP objective
        opt_obj = miqp["objective"]
        for label in ("qaoa", "vqe"):
            r = qres.get(label, {})
            if "error" in r:
                continue
            approx = float(r.get("details", {}).get("objective", np.nan)) / opt_obj if opt_obj != 0 else np.nan
    print(f"{label.upper()} approx ratio vs MIQP:", round(approx, 4))


def run_benchmark(tickers: list[str], outdir: str, sizes: list[int] | None = None, noise_levels: list[float] | None = None, seeds: int = 5):
    import csv, time, math, random
    os.makedirs(outdir, exist_ok=True)
    # PhD-level enriched benchmark output
    path = os.path.join(outdir, "phd_benchmark.csv")
    if sizes is None:
        sizes = sorted(set([min(4, len(tickers)), min(6, len(tickers)), min(8, len(tickers)), len(tickers)]))
    sizes = [int(s) for s in sizes if int(s) >= 2]
    if noise_levels is None:
        noise_levels = [0.0, 0.01]
    fieldnames = [
        "seed", "n_assets", "budget", "noise_depol", "method",
        "ret_is", "risk_is", "ret_oos", "risk_oos", "sharpe_is", "sharpe_oos", "cvar_oos",
        "fval", "approx_ratio", "depth", "gates_2q", "gates_total", "shots", "time_s"
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for n in sizes:
            names, daily, mu, cov = get_returns_covariance(tickers[:n])
            costs = np.std(daily, axis=0)
            B = max(1, n // 3)

            # IS/OOS split
            is_ret, oos_ret = split_is_oos(daily, split=0.25)

            # Classical baselines
            cl = markowitz_mean_variance(mu, cov, risk_tradeoff=1.0, allow_shorting=False)
            w_cl = cl["weights"]
            rf = 0.5  # align objective across rows
            w.writerow({
                "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": "CLASSICAL_SLSQP",
                "ret_is": float(mu @ w_cl), "risk_is": float(w_cl @ cov @ w_cl),
                "ret_oos": float(np.mean(oos_ret @ w_cl) * 252.0), "risk_oos": float(np.var(oos_ret @ w_cl) * 252.0),
                "sharpe_is": sharpe_ratio(is_ret, w_cl), "sharpe_oos": sharpe_ratio(oos_ret, w_cl), "cvar_oos": cvar(oos_ret, w_cl),
                "fval": float(rf * (w_cl @ cov @ w_cl) - (1.0 - rf) * (mu @ w_cl)), "approx_ratio": "",
                "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
            })

            cvx = markowitz_cvxpy(mu, cov, allow_shorting=False)
            w_cvx = cvx["weights"]
            w.writerow({
                "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": "CLASSICAL_CVXPY",
                "ret_is": float(mu @ w_cvx), "risk_is": float(w_cvx @ cov @ w_cvx),
                "ret_oos": float(np.mean(oos_ret @ w_cvx) * 252.0), "risk_oos": float(np.var(oos_ret @ w_cvx) * 252.0),
                "sharpe_is": sharpe_ratio(is_ret, w_cvx), "sharpe_oos": sharpe_ratio(oos_ret, w_cvx), "cvar_oos": cvar(oos_ret, w_cvx),
                "fval": float(rf * (w_cvx @ cov @ w_cvx) - (1.0 - rf) * (mu @ w_cvx)), "approx_ratio": "",
                "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
            })

            # Baselines for approximation: prefer MIQP if available; else exact enumeration when feasible
            opt_obj = None
            baseline_method = None
            solver_name = available_miqp_solver()
            if solver_name:
                # Use MIQP on binary QUBO; we still compute approx ratios using equal-weight objective for consistency
                miqp = miqp_cvxpy_qubo(mu, cov, budget=B, risk_factor=rf, tx_costs=None, tx_penalty=0.0)
                if miqp and miqp.get("objective") is not None:
                    # Convert MIQP solution to equal-weight objective value
                    xv = np.array(miqp.get("x", []), dtype=int)
                    idx = np.where(xv > 0.5)[0]
                    w_eq = np.zeros(n); w_eq[idx] = 1.0 / max(1, len(idx))
                    opt_obj = float(rf * (w_eq @ cov @ w_eq) - (1.0 - rf) * (mu @ w_eq))
                    baseline_method = f"MIQP_{solver_name}"
                    w.writerow({
                        "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": baseline_method,
                        "ret_is": float(mu @ w_eq), "risk_is": float(w_eq @ cov @ w_eq),
                        "ret_oos": float(np.mean(oos_ret @ w_eq) * 252.0), "risk_oos": float(np.var(oos_ret @ w_eq) * 252.0),
                        "sharpe_is": sharpe_ratio(is_ret, w_eq), "sharpe_oos": sharpe_ratio(oos_ret, w_eq), "cvar_oos": cvar(oos_ret, w_eq),
                        "fval": opt_obj, "approx_ratio": 1.0,
                        "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
                    })
            if opt_obj is None:
                # Exact enumeration for equal-weight objective (feasible only if combinations manageable)
                try:
                    exact = miqp_exact_subset(mu, cov, budget=B, risk_factor=rf, tx_costs=None, tx_penalty=0.0, max_states=300000)
                except Exception:
                    exact = None
                if exact is not None:
                    opt_obj = float(exact["objective"])  # already uses equal-weight objective with rf
                    baseline_method = "EXACT_ENUM"
                    w_eq = exact["weights"]
                    w.writerow({
                        "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": baseline_method,
                        "ret_is": float(mu @ w_eq), "risk_is": float(w_eq @ cov @ w_eq),
                        "ret_oos": float(np.mean(oos_ret @ w_eq) * 252.0), "risk_oos": float(np.var(oos_ret @ w_eq) * 252.0),
                        "sharpe_is": sharpe_ratio(is_ret, w_eq), "sharpe_oos": sharpe_ratio(oos_ret, w_eq), "cvar_oos": cvar(oos_ret, w_eq),
                        "fval": opt_obj, "approx_ratio": 1.0,
                        "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
                    })

            # Heuristic baselines (greedy and random-best) for fairness
            sig = np.sqrt(np.maximum(1e-12, np.diag(cov)))
            score = mu / (sig + 1e-12)
            idx_g = np.argsort(-score)[:B]
            w_g = np.zeros(n); w_g[idx_g] = 1.0 / B
            fval_g = float(rf * (w_g @ cov @ w_g) - (1.0 - rf) * (mu @ w_g))
            approx_g = ((fval_g - opt_obj) / (abs(opt_obj) + 1e-12)) if (opt_obj not in (None, 0)) else ""
            w.writerow({
                "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": "GREEDY_mu_sigma",
                "ret_is": float(mu @ w_g), "risk_is": float(w_g @ cov @ w_g),
                "ret_oos": float(np.mean(oos_ret @ w_g) * 252.0), "risk_oos": float(np.var(oos_ret @ w_g) * 252.0),
                "sharpe_is": sharpe_ratio(is_ret, w_g), "sharpe_oos": sharpe_ratio(oos_ret, w_g), "cvar_oos": cvar(oos_ret, w_g),
                "fval": fval_g, "approx_ratio": approx_g,
                "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
            })

            best = None
            for s in range(100):
                idx_r = np.random.choice(n, B, replace=False)
                w_r = np.zeros(n); w_r[idx_r] = 1.0 / B
                val = float(rf * (w_r @ cov @ w_r) - (1.0 - rf) * (mu @ w_r))
                if (best is None) or (val < best[0]):
                    best = (val, w_r)
            fval_rb = best[0]
            w_rbest = best[1]
            approx_rb = ((fval_rb - opt_obj) / (abs(opt_obj) + 1e-12)) if (opt_obj not in (None, 0)) else ""
            w.writerow({
                "seed": "-", "n_assets": n, "budget": B, "noise_depol": 0.0, "method": "RANDOM_best100",
                "ret_is": float(mu @ w_rbest), "risk_is": float(w_rbest @ cov @ w_rbest),
                "ret_oos": float(np.mean(oos_ret @ w_rbest) * 252.0), "risk_oos": float(np.var(oos_ret @ w_rbest) * 252.0),
                "sharpe_is": sharpe_ratio(is_ret, w_rbest), "sharpe_oos": sharpe_ratio(oos_ret, w_rbest), "cvar_oos": cvar(oos_ret, w_rbest),
                "fval": fval_rb, "approx_ratio": approx_rb,
                "depth": "", "gates_2q": "", "gates_total": "", "shots": "", "time_s": ""
            })

            for seed in range(seeds):
                np.random.seed(seed)
                random.seed(seed)
                for noise in noise_levels:
                    t0 = time.perf_counter()
                    qres = portfolio_qubo_results(
                        mu, cov, budget=B, risk_factor=0.5, tx_costs=costs, tx_penalty=0.0005,
                        reps_qaoa=1, maxiter_qaoa=50, maxiter_vqe=100, shots=2048, noise_depol=noise,
                    )
                    t1 = time.perf_counter()
                    for label in ("qaoa", "vqe"):
                        r = qres.get(label, {})
                        if "error" in r:
                            continue
                        w_bin = np.zeros(n)
                        idx = r["details"]["indices"]
                        if len(idx) > 0:
                            w_bin[idx] = 1.0 / len(idx)
                        approx = ""
                        if opt_obj not in (None, 0):
                            cand = float(r["details"]["objective"])
                            approx = (cand - opt_obj) / (abs(opt_obj) + 1e-12)
                        w.writerow({
                            "seed": seed,
                            "n_assets": n,
                            "budget": B,
                            "noise_depol": noise,
                            "method": label.upper(),
                            "ret_is": r["details"]["return"],
                            "risk_is": r["details"]["risk"],
                            "ret_oos": float(np.mean(oos_ret @ w_bin) * 252.0),
                            "risk_oos": float(np.var(oos_ret @ w_bin) * 252.0),
                            "sharpe_is": sharpe_ratio(is_ret, w_bin),
                            "sharpe_oos": sharpe_ratio(oos_ret, w_bin),
                            "cvar_oos": cvar(oos_ret, w_bin),
                            "fval": r.get("fval"),
                            "approx_ratio": approx,
                            "depth": r.get("depth"),
                            "gates_2q": r.get("gates_2q"),
                            "gates_total": r.get("gates_total"),
                            "shots": r.get("shots"),
                            "time_s": round(t1 - t0, 4),
                        })
    print(f"Benchmark saved to {path}")

def parse_args():
    p = argparse.ArgumentParser(description="Comparative study: classical vs quantum portfolio optimization")
    p.add_argument("--tickers", nargs="*", default=["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"], help="Tickers to use (fallback to synthetic if data unavailable)")
    p.add_argument("--budget", type=int, default=2, help="Number of assets to select in QUBO")
    p.add_argument("--risk-tradeoff", type=float, default=1.0, help="Alpha for classical mean-variance objective")
    p.add_argument("--risk-factor-qubo", type=float, default=0.5, help="Risk factor in QUBO mapping (0..1)")
    p.add_argument("--no-plot", action="store_true", help="Disable saving plots")
    p.add_argument("--outdir", default="outputs", help="Directory to save plots")
    p.add_argument("--oos-split", type=float, default=0.25, help="Fraction of data reserved for OOS evaluation (0..1)")
    p.add_argument("--tx-cost-bps", type=float, default=5.0, help="Transaction cost penalty in basis points")
    p.add_argument("--shots", type=int, default=2048, help="Shot count for Aer backend primitives")
    p.add_argument("--reps-qaoa", type=int, default=1, help="QAOA reps (depth)")
    p.add_argument("--reps-vqe", type=int, default=2, help="VQE RealAmplitudes reps")
    p.add_argument("--spsa-iters", type=int, default=200, help="SPSA iterations for QAOA")
    p.add_argument("--cobyla-iters", type=int, default=300, help="COBYLA iterations for VQE")
    p.add_argument("--noise-depol", type=float, default=0.0, help="Depolarizing noise probability (0..1) applied to 1q/2q gates in Aer")
    p.add_argument("--benchmark", action="store_true", help="Run batch benchmarking across asset sizes and save benchmark.csv")
    p.add_argument("--bench-seeds", type=int, default=5, help="Number of random seeds per benchmark cell")
    p.add_argument("--bench-sizes", default="", help="Comma-separated asset sizes to test (default: 4,6,8,N)")
    p.add_argument("--bench-noise", default="0.0,0.01", help="Comma-separated depolarizing noise levels to test")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.benchmark:
        sizes = [int(s) for s in args.bench_sizes.split(',') if s.strip().isdigit()] if args.bench_sizes else None
        noise_levels = [float(x) for x in args.bench_noise.split(',') if x.strip()]
        run_benchmark(args.tickers, args.outdir, sizes=sizes, noise_levels=noise_levels, seeds=args.bench_seeds)
    else:
        run(
        args.tickers,
        args.budget,
        args.risk_tradeoff,
        args.risk_factor_qubo,
        not args.no_plot,
        args.outdir,
        args.oos_split,
        args.tx_cost_bps,
        None if args.shots <= 0 else args.shots,
        args.reps_qaoa,
        args.reps_vqe,
        args.spsa_iters,
        args.cobyla_iters,
        args.noise_depol,
    )
