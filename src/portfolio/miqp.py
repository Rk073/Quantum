from __future__ import annotations

import itertools
import numpy as np
import cvxpy as cp


def miqp_exact_subset(mu: np.ndarray, cov: np.ndarray, budget: int, tx_costs: np.ndarray | None = None, tx_penalty: float = 0.0, risk_factor: float = 0.5, max_states: int | None = 2_000_000):
    """Exact search over subsets of size `budget` to minimize QUBO-like objective.

    Objective: risk_factor * w^T Σ w - (1-risk_factor) * μ^T w + tx_penalty * sum(cost_i x_i)
    with equal weights among selected assets (for fair comparison with QUBO binary selection).

    If the number of combinations exceeds `max_states`, returns None.
    """
    n = len(mu)
    k = int(budget)
    if k < 1 or k > n:
        return None
    import math
    comb_count = int(math.comb(n, k))
    if max_states is not None and comb_count > max_states:
        return None

    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(cov, dtype=float)
    costs = np.zeros(n) if tx_costs is None else np.asarray(tx_costs, dtype=float)

    best = None
    for idx in itertools.combinations(range(n), k):
        idx = np.array(idx)
        w = np.zeros(n)
        w[idx] = 1.0 / k
        ret = mu @ w
        risk = w @ Sigma @ w
        obj = risk_factor * risk - (1.0 - risk_factor) * ret + tx_penalty * float(costs[idx].sum())
        if (best is None) or (obj < best["objective"]):
            best = {
                "indices": idx.tolist(),
                "weights": w,
                "return": float(ret),
                "risk": float(risk),
                "objective": float(obj),
                "x": [int(i in idx) for i in range(n)],
            }
    return best


def available_miqp_solver() -> str | None:
    solvers = set(cp.installed_solvers())
    for s in ("GUROBI", "CPLEX"):
        if s in solvers:
            return s
    return None


def miqp_cvxpy_qubo(mu: np.ndarray, cov: np.ndarray, budget: int, risk_factor: float = 0.5,
                    tx_costs: np.ndarray | None = None, tx_penalty: float = 0.0) -> dict | None:
    """Solve binary QUBO with a commercial MIQP solver via CVXPy if available.

    min x^T Q x + c^T x s.t. sum(x)=B, x in {0,1}
    Q,c match the quantum mapping (same penalties) for apples-to-apples comparison.
    """
    solver = available_miqp_solver()
    if solver is None:
        return None
    n = len(mu)
    lam = float(risk_factor)
    ret_w = float(1.0 - risk_factor)
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(cov, dtype=float)
    B = int(budget)
    P = 10.0 * (abs(mu).max() + np.sqrt(np.maximum(1e-12, np.diag(Sigma))).mean())
    Q = lam * Sigma.copy()
    if n > 1:
        Q += P * (np.ones((n, n)) - np.eye(n))
    c = (-ret_w) * mu + P * (1.0 - 2.0 * B) * np.ones(n)
    if tx_costs is not None and tx_penalty > 0:
        c += tx_penalty * np.asarray(tx_costs, dtype=float)

    x = cp.Variable(n, boolean=True)
    obj = cp.Minimize(cp.quad_form(x, Q) + c @ x)
    cons = [cp.sum(x) == B]
    prob = cp.Problem(obj, cons)
    prob.solve(solver=solver, verbose=False)
    if x.value is None:
        return None
    xv = np.rint(np.asarray(x.value).ravel()).astype(int)
    idx = np.where(xv > 0.5)[0]
    w = np.zeros(n)
    if len(idx) > 0:
        w[idx] = 1.0 / len(idx)
    ret = float(mu @ w)
    risk = float(w @ Sigma @ w)
    return {
        "x": xv.tolist(),
        "indices": idx.tolist(),
        "weights": w,
        "return": ret,
        "risk": risk,
        "objective": float(prob.value),
        "solver": solver,
        "status": prob.status,
    }
