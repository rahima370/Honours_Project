"""
Experiment 3 (main result): tuned ETC vs UCB over a long horizon.

- Baseline instance from stochastic_bandits.py, unit-variance Gaussian rewards.
- ETC uses the best exploration length m for this horizon, chosen on separate
  tuning runs (the true means are used only for this tuning, as an oracle).
- UCB uses delta = 1/n^2, the version analysed in Theorems 7.1 and 7.2.
- Both algorithms read the same pre-sampled rewards: pull j of arm a in run r
  always returns stack[r, a, j] (reward-stack model, Section 4.6 of the book).
- The plot shows the mean cumulative pseudo-regret at every round.

Run:  python horizon_experiment.py            (n = 100,000 and n = 20,000)
      python horizon_experiment.py 50000      (any horizons)
"""
from pathlib import Path
import csv
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

from stochastic_bandits import true_means, seed

OUT = Path(__file__).resolve().parent
REPETITIONS = 50          # evaluation runs per algorithm
TUNING_RUNS = 20000       # separate runs used only to choose ETC's m


def tune_etc_m(means, n, rng):
    """Expected ETC regret for every feasible m, estimated on tuning runs.
    After m pulls per arm the empirical mean of arm a is N(mu_a, 1/m), so the
    committed arm can be simulated directly; regret = m*sum(gaps) + (n - k*m)*gap(committed)."""
    k = len(means)
    gaps = means.max() - means
    ms = np.unique(np.round(np.geomspace(1, n // k, 120)).astype(int))
    expected = []
    for m in ms:
        est = means[None, :] + rng.standard_normal((TUNING_RUNS, k)) / np.sqrt(m)
        # Ties: np.argmax returns the lowest index (ties have probability zero here)
        committed_gap = gaps[np.argmax(est, axis=1)].mean()
        expected.append(m * gaps.sum() + (n - k * m) * committed_gap)
    expected = np.array(expected)
    return int(ms[np.argmin(expected)]), ms, expected


def run(means, n, m, rng):
    k = len(means)
    gaps = means.max() - means
    ids = np.arange(REPETITIONS)
    stack = (rng.standard_normal((REPETITIONS, k, n), dtype=np.float32)
             + means[None, :, None].astype(np.float32))

    # ETC: round-robin exploration of m pulls per arm, then commit to the best empirical mean
    explore = np.tile(gaps, m)                      # gap of the arm played in each exploration round
    emp = stack[:, :, :m].mean(axis=2)
    committed = np.argmax(emp, axis=1)              # ties: lowest index
    etc = np.empty((REPETITIONS, n))
    etc[:, :k * m] = np.cumsum(explore)[None, :]
    etc[:, k * m:] = etc[:, k * m - 1][:, None] + np.outer(gaps[committed], np.arange(1, n - k * m + 1))

    # UCB with delta = 1/n^2: play each arm once, then the largest index
    counts = np.zeros((REPETITIONS, k), dtype=np.int64)
    sums = np.zeros((REPETITIONS, k))
    bonus_log = 2.0 * np.log(float(n) ** 2)
    regret = np.zeros(REPETITIONS)
    ucb_mean = np.empty(n)
    ucb_final = None
    for t in range(n):
        if t < k:
            actions = np.full(REPETITIONS, t)
        else:
            scores = sums / counts + np.sqrt(bonus_log / counts)
            actions = np.argmax(scores, axis=1)     # ties: lowest index
        sums[ids, actions] += stack[ids, actions, counts[ids, actions]]
        counts[ids, actions] += 1
        regret += gaps[actions]
        ucb_mean[t] = regret.mean()
    ucb_final = regret.copy()
    return etc.mean(axis=0), etc[:, -1], ucb_mean, ucb_final, counts.mean(axis=0)


def ci(x):
    return 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def main(horizons):
    means = np.asarray(true_means, dtype=float)
    k = len(means)
    rows = []
    for i, n in enumerate(horizons):
        t0 = time.time()
        m, ms, expected = tune_etc_m(means, n, np.random.default_rng(seed + 7000 + i))
        etc_curve, etc_final, ucb_curve, ucb_final, pulls = run(
            means, n, m, np.random.default_rng(seed + 8000 + i))
        rows.append({'horizon': n, 'etc_m': m,
                     'etc_mean_final_regret': etc_final.mean(), 'etc_ci95': ci(etc_final),
                     'ucb_mean_final_regret': ucb_final.mean(), 'ucb_ci95': ci(ucb_final),
                     'repetitions': REPETITIONS})
        print(f'n={n}: tuned m={m} (expected ETC regret {expected.min():.1f}); '
              f'ETC {etc_final.mean():.1f} +/- {ci(etc_final):.1f}; '
              f'UCB {ucb_final.mean():.1f} +/- {ci(ucb_final):.1f}; '
              f'UCB mean pulls per arm {np.round(pulls).astype(int).tolist()}  ({time.time() - t0:.0f}s)')

        # Checkpoints of the mean curves, for tables in the report
        marks = sorted(set([1000, 5000, 10000, 20000, 50000, 100000, n]) & set(range(1, n + 1)))
        with (OUT / f'horizon_curves_n{n}.csv').open('w', newline='') as f:
            w = csv.writer(f)
            w.writerow(['round', 'etc_mean_regret', 'ucb_mean_regret'])
            for t in marks:
                w.writerow([t, f'{etc_curve[t - 1]:.2f}', f'{ucb_curve[t - 1]:.2f}'])

        x = np.arange(1, n + 1)
        fig, ax = plt.subplots(figsize=(9, 5.5))
        ax.plot(x, etc_curve, color='C1', linewidth=2.2, label=f'ETC, tuned m = {m}')
        ax.plot(x, ucb_curve, color='C2', linewidth=2.2, label='UCB, δ = 1/n²')
        ax.set_xlim(0, n)
        ax.set_ylim(0, None)
        ax.set_xlabel('Round t')
        ax.set_ylabel('Mean cumulative pseudo-regret')
        ax.set_title(f'ETC vs UCB, both tuned for n = {n:,} '
                     f'(means {", ".join(f"{v:g}" for v in means)}; {REPETITIONS} runs)')
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{int(v):,}'))
        ax.grid(alpha=0.25)
        ax.legend(loc='upper left')
        fig.tight_layout()
        fig.savefig(OUT / f'horizon_tuned_n{n}.png', dpi=170)
        plt.close(fig)

    with (OUT / 'horizon_tuned_results.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main([int(a) for a in sys.argv[1:]] or [100000, 20000])
