from __future__ import annotations

import argparse
import os
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def _ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def _agg_mean_std(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    g = df.groupby(by)[col].agg(['mean', 'std', 'count']).reset_index()
    g.rename(columns={'mean': f'{col}_mean', 'std': f'{col}_std', 'count': f'{col}_count'}, inplace=True)
    return g


def plot_approx_ratio_vs_n(df: pd.DataFrame, out: str, out_err: Optional[str] = None):
    d = df[df['method'].isin(['QAOA', 'VQE'])].copy()
    agg = _agg_mean_std(d, ['n_assets', 'noise_depol', 'method'], 'approx_ratio')

    fig, ax = plt.subplots(figsize=(6, 4))
    for (method, noise), sub in agg.groupby(['method', 'noise_depol']):
        sub = sub.sort_values('n_assets')
        label = f"{method}, noise={noise}"
        ax.plot(sub['n_assets'], sub['approx_ratio_mean'], marker='o', label=label)
    ax.set_title('Approximation Gap vs Assets (lower is better)')
    ax.set_xlabel('n_assets')
    ax.set_ylabel('approx_ratio = (f - f_opt)/|f_opt|')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)

    if out_err is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (method, noise), sub in agg.groupby(['method', 'noise_depol']):
            sub = sub.sort_values('n_assets')
            label = f"{method}, noise={noise}"
            x = sub['n_assets']
            y = sub['approx_ratio_mean']
            e = sub['approx_ratio_std'].fillna(0)
            ax.plot(x, y, marker='o', label=label)
            ax.fill_between(x, y - e, y + e, alpha=0.15)
        ax.set_title('Approximation Gap vs Assets (mean±std)')
        ax.set_xlabel('n_assets')
        ax.set_ylabel('approx_ratio')
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_err, dpi=200)
        plt.close(fig)


def plot_sharpe_oos_vs_noise(df: pd.DataFrame, out: str, n_values: Optional[list[int]] = None, out_err: Optional[str] = None):
    d = df[df['method'].isin(['QAOA', 'VQE'])].copy()
    if n_values is not None:
        d = d[d['n_assets'].isin(n_values)]
    agg = _agg_mean_std(d, ['n_assets', 'noise_depol', 'method'], 'sharpe_oos')

    fig, ax = plt.subplots(figsize=(6, 4))
    for (method, n), sub in agg.groupby(['method', 'n_assets']):
        sub = sub.sort_values('noise_depol')
        label = f"{method}, n={n}"
        ax.plot(sub['noise_depol'], sub['sharpe_oos_mean'], marker='o', label=label)
    ax.set_title('OOS Sharpe vs Noise')
    ax.set_xlabel('noise_depol')
    ax.set_ylabel('Sharpe (OOS)')
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)

    if out_err is not None:
        fig, ax = plt.subplots(figsize=(6, 4))
        for (method, n), sub in agg.groupby(['method', 'n_assets']):
            sub = sub.sort_values('noise_depol')
            label = f"{method}, n={n}"
            x = sub['noise_depol']
            y = sub['sharpe_oos_mean']
            e = sub['sharpe_oos_std'].fillna(0)
            ax.plot(x, y, marker='o', label=label)
            ax.fill_between(x, y - e, y + e, alpha=0.15)
        ax.set_title('OOS Sharpe vs Noise (mean±std)')
        ax.set_xlabel('noise_depol')
        ax.set_ylabel('Sharpe (OOS)')
        ax.grid(True, alpha=0.3)
        ax.legend(ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(out_err, dpi=200)
        plt.close(fig)


def plot_depth_and_gates_vs_n(df: pd.DataFrame, out_depth: str, out_gates: str):
    d = df[df['method'].isin(['QAOA', 'VQE'])].copy()
    agg_d = _agg_mean_std(d, ['n_assets', 'method'], 'depth')
    agg_g2 = _agg_mean_std(d, ['n_assets', 'method'], 'gates_2q')

    fig, ax = plt.subplots(figsize=(6, 4))
    for method, sub in agg_d.groupby('method'):
        sub = sub.sort_values('n_assets')
        ax.plot(sub['n_assets'], sub['depth_mean'], marker='o', label=method)
    ax.set_title('Circuit Depth vs Assets')
    ax.set_xlabel('n_assets')
    ax.set_ylabel('depth (mean)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_depth, dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for method, sub in agg_g2.groupby('method'):
        sub = sub.sort_values('n_assets')
        ax.plot(sub['n_assets'], sub['gates_2q_mean'], marker='o', label=method)
    ax.set_title('Two-qubit Gates vs Assets')
    ax.set_xlabel('n_assets')
    ax.set_ylabel('2q gates (mean)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_gates, dpi=200)
    plt.close(fig)


def plot_time_vs_n(df: pd.DataFrame, out: str):
    d = df[df['method'].isin(['QAOA', 'VQE'])].copy()
    agg = _agg_mean_std(d, ['n_assets', 'method'], 'time_s')
    fig, ax = plt.subplots(figsize=(6, 4))
    for method, sub in agg.groupby('method'):
        sub = sub.sort_values('n_assets')
        ax.plot(sub['n_assets'], sub['time_s_mean'], marker='o', label=method)
    ax.set_title('Wall-clock Time vs Assets')
    ax.set_xlabel('n_assets')
    ax.set_ylabel('time_s (mean)')
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_noise_heatmap(df: pd.DataFrame, out: str):
    d = df[df['method'].isin(['QAOA', 'VQE'])].copy()
    p = d.groupby(['n_assets', 'noise_depol', 'method'])['approx_ratio'].mean().reset_index()
    methods = p['method'].unique()
    cols = len(methods)
    fig, axes = plt.subplots(1, cols, figsize=(6*cols, 4), squeeze=False)
    for i, m in enumerate(methods):
        sub = p[p['method'] == m]
        piv = sub.pivot(index='n_assets', columns='noise_depol', values='approx_ratio').sort_index()
        im = axes[0, i].imshow(piv.values, aspect='auto', origin='lower', cmap='viridis')
        axes[0, i].set_title(f'Approx Gap Heatmap ({m})')
        axes[0, i].set_xlabel('noise_depol')
        axes[0, i].set_ylabel('n_assets')
        axes[0, i].set_xticks(range(len(piv.columns)))
        axes[0, i].set_xticklabels([str(c) for c in piv.columns])
        axes[0, i].set_yticks(range(len(piv.index)))
        axes[0, i].set_yticklabels([str(r) for r in piv.index])
        fig.colorbar(im, ax=axes[0, i])
    fig.tight_layout()
    fig.savefig(out, dpi=200)
    plt.close(fig)


def plot_pareto_frontier(df: pd.DataFrame, out_prefix: str, top_n: int = 3):
    d = df.copy()
    agg = d.groupby(['n_assets', 'method'])[['ret_is', 'risk_is']].mean().reset_index()
    ns = sorted(agg['n_assets'].dropna().unique().astype(int))[:top_n]
    for n in ns:
        sub = agg[agg['n_assets'] == n]
        fig, ax = plt.subplots(figsize=(5, 4))
        for method, row in sub.groupby('method'):
            r = row['ret_is'].values
            v = row['risk_is'].values
            ax.scatter(v, r, label=method)
        ax.set_title(f'Return–Risk Scatter (n={n})')
        ax.set_xlabel('Variance (IS)')
        ax.set_ylabel('Return (IS)')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, ncol=2)
        fig.tight_layout()
        fig.savefig(f"{out_prefix}_n{n}.png", dpi=200)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description='Generate report figures from benchmark CSV.')
    p.add_argument('--csv', required=True, help='Path to phd_benchmark.csv')
    p.add_argument('--outdir', default='images', help='Directory to save images')
    args = p.parse_args()

    _ensure_dir(args.outdir)
    df = pd.read_csv(args.csv)

    # Coerce numeric columns
    for col in ['n_assets', 'budget', 'noise_depol', 'approx_ratio', 'sharpe_oos', 'depth', 'gates_2q', 'time_s', 'ret_is', 'risk_is']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    plot_approx_ratio_vs_n(df, os.path.join(args.outdir, 'approx_ratio_vs_n.png'), os.path.join(args.outdir, 'approx_ratio_vs_n_err.png'))
    plot_sharpe_oos_vs_noise(df, os.path.join(args.outdir, 'sharpe_oos_vs_noise.png'), out_err=os.path.join(args.outdir, 'sharpe_oos_vs_noise_err.png'))
    plot_depth_and_gates_vs_n(df, os.path.join(args.outdir, 'depth_vs_n.png'), os.path.join(args.outdir, 'gates2q_vs_n.png'))
    plot_time_vs_n(df, os.path.join(args.outdir, 'time_vs_n.png'))
    plot_noise_heatmap(df, os.path.join(args.outdir, 'approx_ratio_heatmap.png'))
    plot_pareto_frontier(df, os.path.join(args.outdir, 'pareto_is'))
    print(f'Figures written to {args.outdir}')


if __name__ == '__main__':
    main()

