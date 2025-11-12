from __future__ import annotations

import argparse
import os
from typing import Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _coerce_numeric(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_benchmark(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    num_cols = [
        "n_assets",
        "budget",
        "noise_depol",
        "ret_is",
        "risk_is",
        "ret_oos",
        "risk_oos",
        "sharpe_is",
        "sharpe_oos",
        "cvar_oos",
        "fval",
        "approx_ratio",
        "depth",
        "gates_2q",
        "gates_total",
        "shots",
        "time_s",
    ]
    df = _coerce_numeric(df, num_cols)
    return df


def _finalize(ax, title: str, xlabel: str | None = None, ylabel: str | None = None):
    ax.set_title(title)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)


def plot_scaling_approx(df: pd.DataFrame, out_path: str):
    # mean approx ratio vs n_assets for QAOA/VQE
    d = (
        df[df["method"].isin(["QAOA", "VQE"])]
        .groupby(["n_assets", "method"], as_index=False)["approx_ratio"].mean()
        .dropna()
    )
    if d.empty:
        return
    _ensure_dir(os.path.dirname(out_path))
    methods = sorted(d["method"].unique())
    sizes = sorted(d["n_assets"].unique())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in methods:
        sub = d[d["method"] == m].sort_values("n_assets")
        ax.plot(sub["n_assets"], sub["approx_ratio"], marker="o", label=m)
    ax.legend(title="Method")
    _finalize(ax, "Approximation Ratio vs Assets", xlabel="n_assets", ylabel="mean approx_ratio")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_noise_sensitivity(df: pd.DataFrame, out_path: str):
    # select largest n_assets present; plot approx_ratio vs noise for QAOA/VQE
    if df.empty:
        return
    nmax = int(df["n_assets"].dropna().max())
    d = (
        df[(df["n_assets"] == nmax) & (df["method"].isin(["QAOA", "VQE"]))]
        .groupby(["noise_depol", "method"], as_index=False)["approx_ratio"].mean()
        .dropna()
    )
    if d.empty:
        return
    _ensure_dir(os.path.dirname(out_path))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in sorted(d["method"].unique()):
        sub = d[d["method"] == m].sort_values("noise_depol")
        ax.plot(sub["noise_depol"], sub["approx_ratio"], marker="o", label=m)
    ax.legend(title="Method")
    _finalize(ax, f"Noise Sensitivity @ n={nmax}", xlabel="depolarizing noise", ylabel="mean approx_ratio")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_oos_sharpe(df: pd.DataFrame, out_path: str):
    # bar: oos sharpe by method at largest n_assets
    nmax = int(df["n_assets"].dropna().max())
    d = (
        df[df["n_assets"] == nmax]
        .groupby("method", as_index=False)["sharpe_oos"].mean()
        .sort_values("sharpe_oos", ascending=False)
    )
    if d.empty:
        return
    _ensure_dir(os.path.dirname(out_path))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.bar(d["method"], d["sharpe_oos"], color="#4e79a7")
    for tick in ax.get_xticklabels():
        tick.set_rotation(35)
        tick.set_ha("right")
    _finalize(ax, f"OOS Sharpe by Method @ n={nmax}", ylabel="Sharpe (OOS)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_runtime_scaling(df: pd.DataFrame, out_path: str):
    d = (
        df.groupby(["n_assets", "method"], as_index=False)["time_s"].mean().dropna()
    )
    if d.empty:
        return
    _ensure_dir(os.path.dirname(out_path))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for m in sorted(d["method"].unique()):
        sub = d[d["method"] == m].sort_values("n_assets")
        ax.plot(sub["n_assets"], sub["time_s"], marker="o", label=m)
    ax.legend(title="Method")
    _finalize(ax, "Runtime vs Assets (mean)", xlabel="n_assets", ylabel="seconds")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_depth_vs_gates(df: pd.DataFrame, out_path: str):
    # scatter of (depth, gates_2q) for QAOA/VQE
    d = df[df["method"].isin(["QAOA", "VQE"])].dropna(subset=["depth", "gates_2q"])
    if d.empty:
        return
    _ensure_dir(os.path.dirname(out_path))
    fig, ax = plt.subplots(figsize=(6.0, 4.5))
    colors = {"QAOA": "#e15759", "VQE": "#59a14f"}
    for m, sub in d.groupby("method"):
        ax.scatter(sub["depth"], sub["gates_2q"], alpha=0.7, label=m, s=30, color=colors.get(m, None))
    ax.legend(title="Method")
    _finalize(ax, "Gate Depth vs 2Q Gates", xlabel="depth", ylabel="# 2Q gates")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(csv_path: str, outdir: str) -> Tuple[str, ...]:
    df = load_benchmark(csv_path)
    _ensure_dir(outdir)
    f1 = os.path.join(outdir, "fig_scaling_approx_ratio.png")
    f2 = os.path.join(outdir, "fig_noise_sensitivity.png")
    f3 = os.path.join(outdir, "fig_oos_sharpe.png")
    f4 = os.path.join(outdir, "fig_runtime_scaling.png")
    f5 = os.path.join(outdir, "fig_depth_vs_gates.png")
    plot_scaling_approx(df, f1)
    plot_noise_sensitivity(df, f2)
    plot_oos_sharpe(df, f3)
    plot_runtime_scaling(df, f4)
    plot_depth_vs_gates(df, f5)
    return f1, f2, f3, f4, f5


def main():
    ap = argparse.ArgumentParser(description="Aggregate benchmark CSV and render report-ready figures")
    ap.add_argument("--csv", required=True, help="Path to phd_benchmark.csv")
    ap.add_argument("--outdir", default="reports/phd/figures", help="Output directory for figures")
    args = ap.parse_args()
    figs = generate_all_figures(args.csv, args.outdir)
    print("Generated figures:")
    for f in figs:
        print(f" - {f}")


if __name__ == "__main__":
    main()

