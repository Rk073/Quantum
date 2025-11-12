from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import matplotlib.pyplot as plt


def _finalize(fig, ax, title: str, ylabel: str | None = None, rotation: int = 0):
    ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel)
    for label in ax.get_xticklabels():
        label.set_rotation(rotation)
        label.set_ha("right" if rotation else "center")
    fig.tight_layout()


def plot_classical_weights(names: List[str], weights: np.ndarray, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, weights, color="#4e79a7")
    ax.set_xticks(x, names)
    _finalize(fig, ax, title="Classical Weights (Mean-Variance)", ylabel="Weight", rotation=30)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_binary_selection(names: List[str], x_bits: np.ndarray, method_label: str, out_path: str):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x, x_bits, color="#f28e2b")
    ax.set_xticks(x, names)
    _finalize(fig, ax, title=f"Selected Assets ({method_label})", ylabel="Selected (0/1)", rotation=30)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_method_comparison(method_metrics: Dict[str, Dict[str, float]], out_path_returns: str, out_path_risks: str):
    os.makedirs(os.path.dirname(out_path_returns), exist_ok=True)
    methods = list(method_metrics.keys())
    rets = [method_metrics[m]["return"] for m in methods]
    risks = [method_metrics[m]["risk"] for m in methods]

    # Returns
    fig_r, ax_r = plt.subplots(figsize=(6, 3.5))
    ax_r.bar(methods, rets, color="#59a14f")
    _finalize(fig_r, ax_r, title="Expected Return (annualized)", ylabel="Return")
    fig_r.savefig(out_path_returns, dpi=200, bbox_inches="tight")
    plt.close(fig_r)

    # Risks
    fig_v, ax_v = plt.subplots(figsize=(6, 3.5))
    ax_v.bar(methods, risks, color="#e15759")
    _finalize(fig_v, ax_v, title="Portfolio Risk (variance)", ylabel="Variance")
    fig_v.savefig(out_path_risks, dpi=200, bbox_inches="tight")
    plt.close(fig_v)


def save_metrics_csv(
    names: List[str],
    classical_weights: np.ndarray,
    method_metrics: Dict[str, Dict[str, float | list]],
    out_path: str,
):
    import csv
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fieldnames = [
        "method",
        "return",
        "risk",
        "fval",
        "depth",
        "shots",
        "selection_bits",
        "weights",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        # Classical row
        writer.writerow(
            {
                "method": "Classical",
                "return": float(method_metrics["Classical"]["return"]),
                "risk": float(method_metrics["Classical"]["risk"]),
                "fval": "",
                "selection_bits": "",
                "weights": ";".join(f"{n}:{w:.6f}" for n, w in zip(names, classical_weights)),
            }
        )

        for m in (k for k in method_metrics.keys() if k != "Classical"):
            row = {
                "method": m,
                "return": method_metrics[m].get("return", ""),
                "risk": method_metrics[m].get("risk", ""),
                "fval": method_metrics[m].get("fval", ""),
                "depth": method_metrics[m].get("depth", ""),
                "shots": method_metrics[m].get("shots", ""),
                "selection_bits": "".join(str(int(v)) for v in method_metrics[m].get("x", [])) if isinstance(method_metrics[m].get("x", []), (list, tuple, np.ndarray)) else "",
                "weights": "",
            }
            writer.writerow(row)
