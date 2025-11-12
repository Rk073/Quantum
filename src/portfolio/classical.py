from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
import cvxpy as cp


def markowitz_mean_variance(
    mu: np.ndarray,
    cov: np.ndarray,
    risk_tradeoff: float = 1.0,
    allow_shorting: bool = False,
) -> dict:
    """Classical mean-variance optimization.

    Minimizes f(w) = w^T Σ w - α μ^T w
    subject to sum(w)=1 and bounds.

    Returns dict with weights and objective.
    """
    n = len(mu)
    mu = np.asarray(mu)
    cov = np.asarray(cov)

    def obj(w: np.ndarray) -> float:
        return float(w @ cov @ w - risk_tradeoff * (mu @ w))

    cons = ({"type": "eq", "fun": lambda w: np.sum(w) - 1.0},)
    if allow_shorting:
        bounds = None
        w0 = np.ones(n) / n
    else:
        bounds = [(0.0, 1.0)] * n
        w0 = np.ones(n) / n

    res = minimize(obj, w0, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 1000})
    w = res.x if res.success else w0
    return {"weights": w, "objective": obj(w), "success": bool(res.success), "message": res.message}


def markowitz_cvxpy(mu, cov, allow_shorting: bool = False, l2_reg: float = 0.0):
    mu = np.asarray(mu)
    cov = np.asarray(cov)
    n = len(mu)
    w = cp.Variable(n)
    risk = cp.quad_form(w, cov)
    ret = mu @ w
    obj = cp.Minimize(risk - ret)
    cons = [cp.sum(w) == 1]
    if not allow_shorting:
        cons += [w >= 0]
    if l2_reg > 0:
        obj = cp.Minimize(risk - ret + l2_reg * cp.sum_squares(w))
    prob = cp.Problem(obj, cons)
    prob.solve(solver=cp.OSQP, verbose=False)
    wv = w.value if w.value is not None else np.ones(n) / n
    return {"weights": np.asarray(wv).ravel(), "objective": float((wv @ cov @ wv) - (mu @ wv)), "status": prob.status}
