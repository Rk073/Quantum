from __future__ import annotations

import numpy as np

from qiskit_aer import Aer
from qiskit_aer.noise import NoiseModel, depolarizing_error
from qiskit.primitives import BackendEstimatorV2, BackendSamplerV2
from qiskit_algorithms.minimum_eigensolvers import QAOA, SamplingVQE
from qiskit_algorithms.optimizers import COBYLA, SPSA
from qiskit.circuit.library import RealAmplitudes
from qiskit_optimization import QuadraticProgram
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_optimization.algorithms import MinimumEigenOptimizer


def equal_weight_objective(mu: np.ndarray, cov: np.ndarray, x_bits: np.ndarray, risk_factor: float,
                           tx_costs: np.ndarray | None, tx_penalty: float) -> dict:
    """Compute consistent objective/metrics for a binary selection using equal weights.

    Objective: risk_factor * w^T Σ w - (1 - risk_factor) * μ^T w + tx_penalty * sum(cost_i x_i)
    where w is equal-weight over indices with x_i=1.
    """
    x = np.asarray(x_bits, dtype=int).ravel()
    idx = np.where(x > 0.5)[0]
    if len(idx) == 0:
        return {
            "indices": [],
            "weights": np.zeros_like(mu, dtype=float),
            "return": 0.0,
            "risk": 0.0,
            "objective": float("inf"),
        }
    w = np.zeros_like(mu, dtype=float)
    w[idx] = 1.0 / len(idx)
    exp_ret = float(mu @ w)
    risk = float(w @ cov @ w)
    obj = float(risk_factor * risk - (1.0 - risk_factor) * exp_ret)
    if tx_costs is not None and tx_penalty > 0:
        obj += float(tx_penalty) * float(np.asarray(tx_costs, dtype=float)[idx].sum())
    return {"indices": idx.tolist(), "weights": w, "return": exp_ret, "risk": risk, "objective": obj}

def portfolio_qubo_results(
    mu: np.ndarray,
    cov: np.ndarray,
    budget: int,
    risk_factor: float = 0.5,
    tx_costs: np.ndarray | None = None,
    tx_penalty: float = 0.0,
    reps_qaoa: int = 1,
    maxiter_qaoa: int = 200,
    maxiter_vqe: int = 300,
    seed: int | None = 42,
    shots: int | None = None,
    noise_depol: float = 0.0,
):
    n = len(mu)

    # Build QUBO: minimize  risk_factor * x^T Σ x - (1 - risk_factor) * μ^T x + P (sum x - B)^2
    lam = float(risk_factor)
    ret_w = float(1.0 - risk_factor)
    mu = np.asarray(mu, dtype=float)
    Sigma = np.asarray(cov, dtype=float)
    B = int(budget)

    # Penalty weight: scale with problem size and stats
    P = 10.0 * (abs(mu).max() + np.sqrt(np.maximum(1e-12, np.diag(Sigma))).mean())

    # Quadratic term Q and linear term c for x^T Q x + c^T x
    Q = lam * Sigma.copy()
    # penalty off-diagonals: add P to all off-diagonal entries (so 2*P in total for x_i x_j)
    if n > 1:
        Q += P * (np.ones((n, n)) - np.eye(n))

    c = (-ret_w) * mu + P * (1.0 - 2.0 * B) * np.ones(n)
    if tx_costs is not None and tx_penalty > 0:
        c += tx_penalty * np.asarray(tx_costs, dtype=float)
    const = P * (B ** 2)

    qp = QuadraticProgram()
    for i in range(n):
        qp.binary_var(name=f"x_{i}")
    qp.minimize(quadratic=Q, linear=c, constant=const)

    if noise_depol and noise_depol > 0.0:
        from qiskit_aer import AerSimulator
        nm = NoiseModel()
        nm.add_all_qubit_quantum_error(depolarizing_error(noise_depol, 1), ["x", "sx", "ry", "rz", "h"])
        nm.add_all_qubit_quantum_error(depolarizing_error(noise_depol, 2), ["cx", "cz"])
        backend = AerSimulator(noise_model=nm)
    else:
        backend = Aer.get_backend("aer_simulator")
    estimator = BackendEstimatorV2(backend=backend)
    sampler = BackendSamplerV2(backend=backend)

    qaoa_result = None
    try:
        pm = generate_preset_pass_manager(optimization_level=1, target=backend.target)
        qaoa = QAOA(sampler=sampler, optimizer=SPSA(maxiter=maxiter_qaoa, learning_rate=0.05, perturbation=0.05), reps=reps_qaoa, transpiler=pm)
        meo_qaoa = MinimumEigenOptimizer(qaoa)
        res_qaoa = meo_qaoa.solve(qp)
        qaoa_result = res_qaoa
    except Exception as e:
        qaoa_result = e

    # VQE
    ansatz = RealAmplitudes(num_qubits=n, entanglement="full", reps=2).decompose(reps=3)
    svqe = SamplingVQE(sampler=sampler, ansatz=ansatz, optimizer=COBYLA(maxiter=maxiter_vqe))
    meo_vqe = MinimumEigenOptimizer(svqe)
    res_vqe = meo_vqe.solve(qp)

    # Extract solutions and compute consistent equal-weight objective/metrics
    if hasattr(qaoa_result, "x"):
        x_qaoa = np.array(qaoa_result.x, dtype=int)
    else:
        x_qaoa = None
    x_vqe = np.array(res_vqe.x, dtype=int)

    details_vqe = equal_weight_objective(mu, Sigma, x_vqe, risk_factor, tx_costs, tx_penalty)
    qubo_fval_vqe = float(res_vqe.fval)
    details_qaoa = None
    qubo_fval_qaoa = None
    if x_qaoa is not None:
        details_qaoa = equal_weight_objective(mu, Sigma, x_qaoa, risk_factor, tx_costs, tx_penalty)
        qubo_fval_qaoa = float(qaoa_result.fval)

    # Depth and gate-count accounting (best-effort)
    depth_vqe = None
    gates2_vqe = None
    gatest_vqe = None
    try:
        pm_depth = generate_preset_pass_manager(optimization_level=1, target=backend.target)
        tc = pm_depth.run(ansatz)
        depth_vqe = tc.depth()
        ops = tc.count_ops()
        gates2_vqe = int(ops.get('cx', 0) + ops.get('cz', 0) + ops.get('swap', 0))
        gatest_vqe = int(sum(ops.values()))
    except Exception:
        pass

    depth_qaoa = None
    gates2_qaoa = None
    gatest_qaoa = None
    try:
        if 'qaoa' in locals() and hasattr(qaoa, 'ansatz') and qaoa.ansatz is not None:
            pm_depth = generate_preset_pass_manager(optimization_level=1, target=backend.target)
            tq = pm_depth.run(qaoa.ansatz)
            depth_qaoa = tq.depth()
            opsq = tq.count_ops()
            gates2_qaoa = int(opsq.get('cx', 0) + opsq.get('cz', 0) + opsq.get('swap', 0))
            gatest_qaoa = int(sum(opsq.values()))
    except Exception:
        pass

    out = {
        "vqe": {
            "x": x_vqe.tolist(),
            "fval": float(details_vqe["objective"]),
            "qubo_fval": qubo_fval_vqe,
            "details": details_vqe,
            "depth": depth_vqe,
            "gates_2q": gates2_vqe,
            "gates_total": gatest_vqe,
            "shots": shots,
        },
    }
    if x_qaoa is None:
        out["qaoa"] = {"error": str(qaoa_result)}
    else:
        out["qaoa"] = {
            "x": x_qaoa.tolist(),
            "fval": float(details_qaoa["objective"]),
            "qubo_fval": qubo_fval_qaoa,
            "details": details_qaoa,
            "depth": depth_qaoa,
            "gates_2q": gates2_qaoa,
            "gates_total": gatest_qaoa,
            "shots": shots,
        }
    return out
