"""
Theory overlays for Experiment 3 (time horizon).
Reads time_horizon_results.csv produced by stochastic_bandits.py and plots UCB's
measured regret against:
  - Theorem 7.1 upper bound:      3*sum(gaps) + sum_{gap>0} 16 log(n) / gap
  - Theorem 16.2 asymptotic lower bound (unit Gaussian, d_inf = gap^2/2):
                                   sum_{gap>0} (2 / gap) * log(n)
  - Theorem 15.2 minimax floor:    (1/27) * sqrt((k-1) n)
Run after stochastic_bandits.py:  python theory_overlays.py
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from stochastic_bandits import true_means, repetitions

OUT = Path(__file__).resolve().parent


def theory_curves(means, n):
    gaps = np.max(means) - means
    pos = gaps[gaps > 0]
    k = len(means)
    n = np.asarray(n, dtype=float)
    upper_71 = 3 * gaps.sum() + np.sum(16.0 / pos) * np.log(n)
    lai_robbins = np.sum(2.0 / pos) * np.log(n)
    minimax = np.sqrt((k - 1) * n) / 27.0
    return upper_71, lai_robbins, minimax


def main():
    means = np.asarray(true_means, dtype=float)
    with (OUT / 'time_horizon_results.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['algorithm'] == 'UCB']
    rows.sort(key=lambda r: int(r['horizon']))
    n_pts = np.array([int(r['horizon']) for r in rows])
    reg = np.array([float(r['mean_final_regret']) for r in rows])
    ci = 1.96 * np.array([float(r['standard_error']) for r in rows])

    grid = np.geomspace(n_pts.min(), n_pts.max(), 200)
    up, lr, mm = theory_curves(means, grid)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(grid, up, '--', color='0.35', linewidth=2,
            label='Upper bound (4.4): 3ΣΔᵢ + Σ 16 log(n)/Δᵢ')
    ax.plot(grid, lr, ':', color='0.15', linewidth=2,
            label='Asymptotic lower bound (5.5): Σ (2/Δᵢ) log(n)')
    ax.plot(grid, mm, '-.', color='0.55', linewidth=2,
            label='Minimax lower bound (Thm 5.2): (1/27)√((k−1)n)')
    ax.errorbar(n_pts, reg, yerr=ci, fmt='o-', color='C2', linewidth=2,
                markersize=8, capsize=3, label='UCB measured (mean ± 95% CI)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(n_pts, [f'{n:,}' for n in n_pts])
    ax.set_xlabel('Time horizon n (log scale)')
    ax.set_ylabel('Final cumulative pseudo-regret (log scale)')
    ax.set_title('UCB regret vs theoretical bounds (means ' + ', '.join(f'{m:g}' for m in means) + f'; {repetitions} runs)')
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='center left', bbox_to_anchor=(0.01, 0.40), fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / 'ucb_vs_theory_bounds.png', dpi=170)
    plt.close(fig)

    print(f'{"n":>6} {"UCB":>8} {"Thm7.1 UB":>10} {"Thm16.2 LB":>11} {"Thm15.2 LB":>11}')
    u, l, m = theory_curves(means, n_pts)
    for i, n in enumerate(n_pts):
        print(f'{n:6d} {reg[i]:8.1f} {u[i]:10.1f} {l[i]:11.1f} {m[i]:11.1f}')


if __name__ == '__main__':
    main()
