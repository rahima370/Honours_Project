"""
Additional experiments (lower bounds and experiments part).
Reuses batch_experiments() from stochastic_bandits.py so ETC and UCB are exactly
the implementations used in Experiments 1-3 (same rewards model, delta = 1/n^2).

Experiment 4: expected ETC regret as a function of m on the baseline instance.
Experiment 5: two-armed gap sweep (regret vs Delta) with the Eq. (6.6) ETC bound
              and the Theorem 7.1 UCB bound (book Figs 6.1 / 7.1 setting).
Experiment 6: worst-case regret over a grid of gaps as the horizon grows,
              compared with the Theorem 15.2 minimax lower bound and the
              Theorem 7.2 upper bound.
Run:  python extra_experiments.py   (about 1-2 minutes)
"""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from stochastic_bandits import batch_experiments, true_means, repetitions, seed, number_rounds
from horizon_experiment import tune_etc_m

# Experiments 5 and 6 are separate two-armed studies with their own number of runs
SWEEP_RUNS = 500

OUT = Path(__file__).resolve().parent


def write_csv(name, rows):
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def stats(x):
    x = np.asarray(x, dtype=float)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))


# ---------------------------------------------------------------- Experiment 4
def m_sweep(n=number_rounds):
    """Expected ETC regret for every m on the baseline instance, from tune_etc_m
    (20,000 runs per m), with Experiment 1's measured points and UCB for reference."""
    print('\nEXPERIMENT 4: EXPECTED ETC REGRET AS A FUNCTION OF m')
    means = np.asarray(true_means, dtype=float)
    best_m, ms, expected = tune_etc_m(means, n, np.random.default_rng(seed + 4000))
    rows = [{'m': int(m), 'expected_regret': float(r)} for m, r in zip(ms, expected)]
    write_csv('m_sweep_results.csv', rows)
    with (OUT / 'gaussian_results.csv').open() as f:
        exp1 = list(csv.DictReader(f))
    pts = [r for r in exp1 if r['algorithm'].startswith('ETC')]
    ucb = next(r for r in exp1 if r['algorithm'] == 'UCB')
    ucb_mu, ucb_se = float(ucb['mean_final_regret']), float(ucb['standard_error'])
    best_r = float(expected.min())
    print(f'  best m = {best_m}, expected regret {best_r:.1f}; UCB measured {ucb_mu:.1f} +/- {1.96 * ucb_se:.1f}')
    for m in [1, 10, 50, 100, 250, 500, 1000, 5000, n // len(means)]:
        j = int(np.argmin(np.abs(ms - m)))
        print(f'  m~{m}: m={ms[j]} expected regret {expected[j]:.1f}')

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(ms, expected, '-', color='C1', linewidth=2.2, label='ETC, expected regret (20,000 runs per m)')
    ax.errorbar([int(r['algorithm'].split('=')[1][:-1]) for r in pts],
                [float(r['mean_final_regret']) for r in pts],
                yerr=[1.96 * float(r['standard_error']) for r in pts],
                fmt='o', color='C1', markersize=7, capsize=3, alpha=0.8,
                label=f'ETC, Experiment 1 ({repetitions} runs, 95% CI)')
    ax.axhline(ucb_mu, color='C2', linewidth=2.2, label=f'UCB, Experiment 1 ({ucb_mu:.0f})')
    ax.annotate(f'best m = {best_m}\n({best_r:.0f})', (best_m, best_r), xytext=(70, -45),
                textcoords='offset points', ha='center', fontsize=9,
                arrowprops=dict(arrowstyle='-', color='0.4'))
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('ETC exploration length m (pulls per arm, log scale)')
    ax.set_ylabel('Final pseudo-regret (log scale)')
    ax.set_title(f'Experiment 4: ETC regret vs m (baseline instance, n = {n:,})')
    ax.grid(alpha=0.25, which='both')
    ax.legend(loc='upper center')
    fig.tight_layout()
    fig.savefig(OUT / 'etc_regret_vs_m.png', dpi=170)
    plt.close(fig)
    return rows


# ---------------------------------------------------------------- Experiment 5
def etc_oracle_m(n, gap):
    """Eq. (6.5) of the book: requires knowing the gap."""
    m = int(np.ceil(4.0 / gap ** 2 * np.log(n * gap ** 2 / 4.0))) if n * gap ** 2 > 4 else 1
    return int(min(max(1, m), n // 2))


def gap_sweep(n=1000, fixed_ms=(25, 50, 100)):
    print('\nEXPERIMENT 5: TWO-ARMED GAP SWEEP (REGRET VS DELTA)')
    gaps = np.round(np.linspace(0.02, 1.0, 25), 4)
    rows = []
    for j, gap in enumerate(gaps):
        means = np.array([0.0, -gap])
        m_opt = etc_oracle_m(n, gap)
        grid = [m for m in [1, 2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 200, 300, 400, 500]
                if 2 * m <= n]
        ms = sorted(set(list(fixed_ms) + [m_opt] + grid))
        rng = np.random.default_rng(seed + 5000 + j)
        _, finals, _ = batch_experiments(means, n, SWEEP_RUNS, ms, rng)
        row = {'gap': float(gap), 'oracle_m': m_opt}
        for m in fixed_ms:
            row[f'etc_m{m}'], row[f'etc_m{m}_se'] = stats(finals[f'ETC (m={m})'])
        row['etc_oracle'], row['etc_oracle_se'] = stats(finals[f'ETC (m={m_opt})'])
        best_m = min(grid, key=lambda m: finals[f'ETC (m={m})'].mean())
        row['best_m_hindsight'] = best_m
        row['etc_best'], row['etc_best_se'] = stats(finals[f'ETC (m={best_m})'])
        row['ucb'], row['ucb_se'] = stats(finals['UCB'])
        row['bound_eq_6_6'] = min(n * gap, gap + 4.0 / gap * (1 + max(0.0, np.log(n * gap ** 2 / 4.0))))
        row['bound_thm_7_1'] = min(n * gap, 3 * gap + 16 * np.log(n) / gap)
        rows.append(row)
        print(f'  gap={gap:5.3f} oracle m={m_opt:4d} ETC(oracle)={row["etc_oracle"]:7.2f}  '
              f'best m={best_m:4d} ETC(best)={row["etc_best"]:7.2f}  UCB={row["ucb"]:7.2f}')
    write_csv('gap_sweep_results.csv', rows)

    g = [r['gap'] for r in rows]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, m in enumerate(fixed_ms):
        ax.plot(g, [r[f'etc_m{m}'] for r in rows], '-', color=f'C{i + 3}', linewidth=1.7,
                label=f'ETC (m={m})')
    ax.errorbar(g, [r['etc_oracle'] for r in rows], yerr=[1.96 * r['etc_oracle_se'] for r in rows],
                fmt='-', color='C1', linewidth=2.2, label='ETC (m from Eq. (3.6), knows Δ)')
    ax.plot(g, [r['etc_best'] for r in rows], '-', color='C6', linewidth=2.2,
            label='ETC (best m in hindsight)')
    ax.errorbar(g, [r['ucb'] for r in rows], yerr=[1.96 * r['ucb_se'] for r in rows],
                fmt='-', color='C2', linewidth=2.2, label='UCB (δ = 1/n²)')
    ax.plot(g, [r['bound_eq_6_6'] for r in rows], ':', color='C1', linewidth=1.8,
            label='ETC bound, Eq. (6.6) of [1]')
    ax.plot(g, [r['bound_thm_7_1'] for r in rows], '--', color='C2', linewidth=1.8,
            label='UCB bound (4.4)')
    ax.set_ylim(0, 1.6 * max(max(r[f'etc_m{m}'] for r in rows) for m in fixed_ms))
    ax.set_xlabel('Gap Δ between the two arms')
    ax.set_ylabel('Mean final pseudo-regret')
    ax.set_title(f'Experiment 5: regret vs gap (k=2, n={n}, {SWEEP_RUNS} runs)')
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9, ncol=2, loc='upper right', framealpha=1)
    fig.tight_layout()
    fig.savefig(OUT / 'regret_vs_gap_k2.png', dpi=170)
    plt.close(fig)
    return rows


# ---------------------------------------------------------------- Experiment 6
def worst_case(horizons=(250, 500, 1000, 2000, 5000, 10000, 20000), k=2):
    print('\nEXPERIMENT 6: WORST-CASE REGRET OVER GAPS VS HORIZON')
    gaps = np.geomspace(0.01, 1.0, 16)
    rows = []
    for i, n in enumerate(horizons):
        m_blind = max(1, min(n // k, int(np.ceil((n / k) ** (2 / 3)))))  # same rule as Exp 3
        best = {'UCB': (-1, None, 0), 'ETC': (-1, None, 0)}
        for j, gap in enumerate(gaps):
            means = np.array([0.0] + [-gap] * (k - 1))
            rng = np.random.default_rng(seed + 6000 + 100 * i + j)
            _, finals, _ = batch_experiments(means, n, SWEEP_RUNS, [m_blind], rng)
            for name, key in [('UCB', 'UCB'), ('ETC', f'ETC (m={m_blind})')]:
                mu, se = stats(finals[key])
                if mu > best[name][0]:
                    best[name] = (mu, float(gap), se)
        row = {'horizon': n, 'etc_m': m_blind,
               'ucb_worst_regret': best['UCB'][0], 'ucb_worst_gap': best['UCB'][1],
               'ucb_se': best['UCB'][2],
               'etc_worst_regret': best['ETC'][0], 'etc_worst_gap': best['ETC'][1],
               'etc_se': best['ETC'][2],
               'minimax_lower_bound_thm_15_2': np.sqrt((k - 1) * n) / 27,
               'ucb_upper_bound_thm_7_2': 8 * np.sqrt(n * k * np.log(n)) + 3 * (k - 1)}
        rows.append(row)
        print(f'  n={n:6d}  UCB worst={row["ucb_worst_regret"]:7.2f} (gap {row["ucb_worst_gap"]:.3f})  '
              f'ETC(m={m_blind}) worst={row["etc_worst_regret"]:7.2f} (gap {row["etc_worst_gap"]:.3f})')
    write_csv('worst_case_results.csv', rows)

    ns = np.array([r['horizon'] for r in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(ns, [r['ucb_upper_bound_thm_7_2'] for r in rows], '--', color='0.35', linewidth=2,
            label='UCB upper bound, Thm 7.2 of [1]: 8√(nk log n) + 3ΣΔᵢ')
    ax.errorbar(ns, [r['etc_worst_regret'] for r in rows], yerr=[1.96 * r['etc_se'] for r in rows],
                fmt='s-', color='C1', linewidth=2, markersize=7, capsize=3,
                label='ETC, m ≈ (n/k)^(2/3), worst gap')
    ax.errorbar(ns, [r['ucb_worst_regret'] for r in rows], yerr=[1.96 * r['ucb_se'] for r in rows],
                fmt='o-', color='C2', linewidth=2, markersize=8, capsize=3, label='UCB, worst gap')
    ax.plot(ns, [r['minimax_lower_bound_thm_15_2'] for r in rows], '-.', color='0.55', linewidth=2,
            label='Minimax lower bound (Thm 5.2): (1/27)√((k−1)n)')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xticks(ns, [f'{int(n):,}' for n in ns], fontsize=8)
    ax.set_xlabel('Time horizon n (log scale)')
    ax.set_ylabel('Worst-case mean pseudo-regret over gaps (log scale)')
    ax.set_title(f'Experiment 6: worst-case regret vs horizon (k={k}, {SWEEP_RUNS} runs per gap)')
    ax.grid(alpha=0.25, which='both')
    ax.legend(fontsize=9, loc='upper left')
    fig.tight_layout()
    fig.savefig(OUT / 'worst_case_vs_horizon.png', dpi=170)
    plt.close(fig)

    # empirical growth exponent (slope on log-log) between first and last horizon
    for key in ['ucb_worst_regret', 'etc_worst_regret']:
        y = np.array([r[key] for r in rows])
        slope = np.polyfit(np.log(ns), np.log(y), 1)[0]
        print(f'  log-log slope of {key}: {slope:.3f}  (√n would be 0.5)')
    return rows


if __name__ == '__main__':
    import sys
    todo = sys.argv[1:] or ['4', '5', '6']
    if '4' in todo: m_sweep()
    if '5' in todo: gap_sweep()
    if '6' in todo: worst_case()
