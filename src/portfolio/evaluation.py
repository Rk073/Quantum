from __future__ import annotations

import numpy as np


def sharpe_ratio(returns: np.ndarray, weights: np.ndarray, risk_free: float = 0.0) -> float:
    # daily portfolio returns
    pr = returns @ weights
    ex = pr - risk_free / 252.0
    mu = np.mean(ex)
    sd = np.std(ex, ddof=1) + 1e-12
    return float(np.sqrt(252.0) * mu / sd)


def cvar(returns: np.ndarray, weights: np.ndarray, alpha: float = 0.95) -> float:
    pr = returns @ weights
    losses = -pr
    q = np.quantile(losses, alpha)
    tail = losses[losses >= q]
    if tail.size == 0:
        return 0.0
    return float(np.mean(tail))


def split_is_oos(returns: np.ndarray, split: float = 0.25):
    n = returns.shape[0]
    k = int(round(n * (1.0 - split)))
    k = max(30, min(n - 1, k))
    return returns[:k], returns[k:]

