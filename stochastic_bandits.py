"""
Honours Project: Stochastic Bandits
ETC and UCB are implemented on a synthetic 1-subgaussian Gaussian bandit.
"""

from pathlib import Path
import numpy as np
import matplotlib
import csv
matplotlib.use('Agg')  
import matplotlib.pyplot as plt

# Baseline environment: five fixed unknown-to-the-policy means. Arm 0 is optimal.
# True mean reward for each arm 
true_means = np.array([0.90, 0.15, 0.80, 0.01, 0.50])
# Number of decision rounds (time horizon n)
number_rounds = 50000
# Number of independent Monte Carlo repetitions per experiment.
repetitions = 20
# Different choices of the exploration length m per arm for ETC.
# Each budget m is the number of initial pulls per arm, so exploration lasts k*m rounds.
etc_m_value = [50, 100, 250, 500, 1000]
# This seed makes the random reward generation reproducible.
seed = 42 
# Reward gaps experiment
gap_scenarios = {
    'easy': np.array([0.90, 0.15, 0.30, 0.01, 0.50]),
    'moderate': np.array([0.90, 0.15, 0.80, 0.01, 0.50]),
    'difficult': np.array([0.90, 0.15, 0.89, 0.01, 0.50]),
}
# Time horizons experiment
horizons = [1000, 2500, 5000, 10000, 20000, 50000]

OUTPUT_DIRECTORY = Path(__file__).resolve().parent

# ETC implementation
def run_etc(means, n, m, random_number_generator):
    # Convert means to a floating-point array and determine the number of arms k.
    means = np.asarray(means,dtype=float)
    k = len(means)
    # Reject budgets that cannot complete the prescribed exploration within n rounds.
    if not (1 <= m and k * m <= n):
            raise ValueError('ETC requires 1 <= m and k*m <= n')
    # Maintain observed reward sums and pull counts for each arm.
    sums = np.zeros(k,dtype=float)
    counts = np.zeros(k, dtype=int)
    # Store the cumulative pseudo-regret after every round.
    cumulative_regret = np.zeros(n,dtype=float)
    regret = 0.0
    # The true optimal mean is used for evaluation only, not for choosing an arm.
    max_mean = float(np.max(means))
    # No arm has been selected for permanent exploitation yet.
    committed_arm = None

    for i in range(n):
        # Exploration
        if i < m * k:
            # Cycle through all k arms so each is sampled exactly m times.
            arm = i % k
        else:
            # Commitment
            if committed_arm is None:
                 # Choose the arm with the largest empirical mean once, then keep it for all remaining rounds.
                committed_arm = int(np.argmax(sums/counts))
            arm = committed_arm

        # Reward for each selected arm
        # Draw one observed reward from N(μ_arm, 1). Unit variance gives 1-subgaussian noise.
        reward = random_number_generator.normal(loc=means[arm],scale=1.0)
        sums[arm] += reward
        counts[arm] += 1

        # The pseudo-regret uses expected means
        # Add the selected arm gap Δ_i = μ* - μ_i, not the noisy realized reward loss.
        regret += max_mean - means[arm]
        cumulative_regret[i] = regret

    # Return the entire path of cumulative pseudo-regret.
    return cumulative_regret

#---------------------------------------------------------------------------------------------------------------

# UCB implementation
def select_arm(pull_counts, empirical_means, n):
    # Determine k from the current pull-count array.
    n_arms = len(pull_counts)
    
    # UCB requires that each arm is pulled at least once before calculating the UCB scores. 
    # This showcases the optimism in the face of uncertainty principle.
    for i in range(n_arms):
        # Unobserved arms are selected first to avoid division by zero in the UCB index.
        if pull_counts[i] == 0:
            return i

    # Defining the confidence level
    delta = 1.0 / (n ** 2)

    # With delta = 1/n^2, the bonus is sqrt(4*log(n)/T_i). It shrinks as arm i is sampled.
    exploration_bonus = np.sqrt((2.0 * np.log(1.0 / delta)) / pull_counts)
    # Optimism: combine estimated reward with uncertainty to balance exploration and exploitation.
    ucb_scores = empirical_means + exploration_bonus

    # Select the arm with the largest upper confidence index (first index on ties).
    return int(np.argmax(ucb_scores))

def update_arm(pull_counts, empirical_means, chosen_arm, reward):
    # Increment the number of observations of the chosen arm before updating its mean.
    pull_counts[chosen_arm] += 1
    num_times_pulled = pull_counts[chosen_arm]
    current_value = empirical_means[chosen_arm]
    
    # Incremental average update
    empirical_means[chosen_arm] = current_value + (reward - current_value) / num_times_pulled

def run_ucb(true_means, n, random_number_generator=None):
    # Use a reproducible generator when none is supplied by the caller.
    if random_number_generator is None:
        random_number_generator = np.random.default_rng(seed)

    means = np.asarray(true_means, dtype=float)
    n_arms = len(means)
    pull_counts = np.zeros(n_arms,dtype=int)
    empirical_means = np.zeros(n_arms,dtype=float)
    optimal_mean = float(np.max(means))
    cumulative_regret = 0.0
    regret_history = np.zeros(n, dtype=float)
    
    for t in range(n):

        # Choose an arm using observed statistics only. n is the known horizon, not the current round.
        chosen_arm = select_arm(pull_counts, empirical_means, n)
        # The simulator uses the hidden true mean to generate the selected arm reward.
        reward = random_number_generator.normal(loc=true_means[chosen_arm], scale=1.0)
        update_arm(pull_counts, empirical_means, chosen_arm, reward)
        
        # regret calculation
        cumulative_regret += optimal_mean - means[chosen_arm] 

        # for graphing purposes, this will show the cumulative regret at each time step
        regret_history[t] = cumulative_regret

    # Return final arm statistics and the cumulative pseudo-regret trajectory.
    return pull_counts, empirical_means, regret_history

# The experiments below use this batched implementation rather than calling the single-run functions.
def batch_experiments(means, n, repeat_count, exploration_lengths, rng):
    """Vectorized Monte Carlo; shared potential rewards ensure a fair, reproducible comparison.
       potential[r, t, a] is an independent N(mean[a],1) reward.
       Each policy accesses ONLY potential[r,t,chosen_arm], never unselected arms' rewards.
    """
    k = len(means)
    potential = rng.standard_normal((repeat_count, n, k)) + means[None, None, :]
    ids = np.arange(repeat_count)
    gaps = np.max(means) - means
    curves, finals, arm_fractions = {}, {}, {}

    for m in exploration_lengths:
        counts = np.zeros((repeat_count, k), dtype=int)
        sums = np.zeros((repeat_count, k), dtype=float)
        regret = np.zeros(repeat_count, dtype=float)
        curve = np.empty((repeat_count, n), dtype=float)
        committed = None
        for t in range(n):
            if t < m * k:
                actions = np.full(repeat_count, t%k, dtype=int)
            else:
                if committed is None:
                    committed = np.argmax(sums/counts, axis=1)
                actions = committed
            observations = potential[ids, t, actions]
            sums[ids, actions] += observations
            counts[ids, actions] += 1
            regret += gaps[actions]
            curve[:, t] = regret
        name = f'ETC (m={m})'
        curves[name], finals[name] = curve.mean(axis=0), curve[:, -1].copy()
        arm_fractions[name] = counts.mean(axis=0)/n

    counts = np.zeros((repeat_count, k), dtype=int)
    sums = np.zeros((repeat_count, k), dtype=float)
    regret = np.zeros(repeat_count, dtype=float)
    curve = np.empty((repeat_count, n), dtype=float)
    bonus_log = 2.0 * np.log(n ** 2)

    for t in range(n):
        if t < k:
            actions = np.full(repeat_count, t, dtype=int)
        else:
            scores = (sums/np.maximum(counts, 1)
                      + np.sqrt(bonus_log / np.maximum(counts, 1)))
            actions = np.argmax(scores, axis=1)
        observations = potential[ids, t, actions]
        counts[ids, actions] += 1
        sums[ids, actions] += observations
        regret += gaps[actions]
        curve[:, t] = regret
    curves['UCB'], finals['UCB'] = curve.mean(axis=0), curve[:, -1].copy()
    arm_fractions['UCB'] = counts.mean(axis=0) / n

    return curves, finals, arm_fractions

def write_csv(filename, rows):
    # Write an experiment's summary table into the script folder.
    if not rows:
        return
    with (OUTPUT_DIRECTORY/filename).open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize_final(name, data, arm_fractions, means):
    #Summarize the 500 Monte Carlo regrets and arm-selection frequencies.
    mean_regret = float(np.mean(data))
    se = float(np.std(data, ddof=1)/np.sqrt(len(data)))
    optimal = np.max(means)
    return {
        'algorithm': name,
        'mean_final_regret': mean_regret,
        'standard_error': se,
        'ci95_lower': mean_regret - 1.96 * se,
        'ci95_upper': mean_regret + 1.96 * se,
        'suboptimal_fraction': float(np.sum(arm_fractions[means < optimal])),
    }

def compare_scenarios():
    """REWARD GAPS EXPERIMENT: how does the gap between the top two means change regret?
    Same arms, horizon and ETC budgets as the baseline; only arm 2 changes.
    Each scenario generates its own seeded rewards.
    """
    print('\nREWARD GAPS EXPERIMENT')
    rows = []
    for scenario_index, (label, means) in enumerate(gap_scenarios.items()):
        # Separate RNG per case means experiments are reproducible even if reordered.
        rng = np.random.default_rng(seed + 1000 + scenario_index)
        curves, finals, fractions = batch_experiments(
            means, number_rounds, repetitions, etc_m_value, rng
        )
        gaps = np.max(means) - means
        positive_gaps = gaps[gaps > 0]
        minimum_gap = float(np.min(positive_gaps)) if len(positive_gaps) else 0.0
        for algo, data in finals.items():
            row = summarize_final(algo, data, fractions[algo], means)
            rows.append({'scenario': label, 'minimum_positive_gap': minimum_gap,
                         'horizon': number_rounds, **row})
            print(f'  {label:9} {algo:15} regret={row["mean_final_regret"]:9.2f} '
                  f'+/- {1.96 * row["standard_error"]:.2f} (95% CI half-width)')
    write_csv('reward_gap_results.csv', rows)

    # Grouped bars, one group for each environment. Include UCB and every ETC budget.
    algorithms = [f'ETC (m={m})' for m in etc_m_value] + ['UCB']
    scenario_names = list(gap_scenarios)
    x = np.arange(len(scenario_names))
    fig, ax = plt.subplots(figsize=(12, 6))
    barwidth = 0.12
    for a, algo in enumerate(algorithms):
        selected = [next(r for r in rows if r['scenario'] == sc and r['algorithm'] == algo)
                    for sc in scenario_names]
        y = [r['mean_final_regret'] for r in selected]
        err = [1.96*r['standard_error'] for r in selected]
        ax.bar(x + (a - 2.5)*barwidth, y, barwidth, yerr=err, capsize=2, label=algo)
    ax.set_xticks(x, ['Easy (0.40)', 'Moderate (0.10)', 'Difficult (0.01)'])
    ax.set_ylabel('Mean final cumulative pseudo-regret')
    ax.set_xlabel('Gap between the two highest mean rewards')
    ax.set_title(f'Reward-gap comparison (n={number_rounds}, {repetitions} repetitions)')
    ax.legend(ncol=3)
    ax.grid(axis='y', alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIRECTORY/'reward_gap_comparison.png', dpi=170)
    plt.close(fig)
    return rows

def horizon_dependent_m(n, k):
    """A simple horizon-dependent ETC schedule for exploration-budget sensitivity.
    This is a heuristic, not a claim of minimax-optimal tuning.
    """
    return max(1, min(n//k, int(np.ceil((n/k) ** (2/3)))))

def compare_horizons():
    """TIME HORIZONS EXPERIMENT: mean final regret as the horizon grows.
    ETC with fixed m=500 is compared with ETC using a heuristic, growing m,
    plus the original horizon-aware UCB. We recompute UCB's bonus for each n.
    The expected regret logarithmic upper bound is instance-dependent.
    """
    print('\nTIME HORIZONS EXPERIMENT')
    rows = []
    k = len(true_means)
    for index, n in enumerate(horizons):
        budgets = sorted(set([500, horizon_dependent_m(n, k)]))
        budgets = [m for m in budgets if m * k <= n]
        rng = np.random.default_rng(seed + 2000 + index)
        _, finals, fractions = batch_experiments(
            true_means, n, repetitions, budgets, rng
        )
        for algo, data in finals.items():
            summary = summarize_final(algo, data, fractions[algo], true_means)
            rows.append({'horizon': n, 'etc_m': int(algo.split('=')[1][:-1]) if algo.startswith('ETC') else '',
                         'exploration_rule': ('fixed m=500' if algo == 'ETC (m=500)' else
                                              'horizon-dependent m' if algo.startswith('ETC') else 'UCB'),
                         **summary, 'mean_regret_div_log_n': summary['mean_final_regret']/np.log(n)})
            print(f'  n={n:5d} {algo:15} regret={summary["mean_final_regret"]:9.2f}')
    write_csv('time_horizon_results.csv', rows)

    fig, ax = plt.subplots(figsize=(10, 6))
    for label, match in [
        ('ETC (m=500)', lambda r: r['algorithm'] == 'ETC (m=500)'),
        ('ETC (horizon-dependent m)', lambda r: r['exploration_rule'] == 'horizon-dependent m'),
        ('UCB', lambda r: r['algorithm'] == 'UCB'),
    ]:
        points = sorted([r for r in rows if match(r)], key=lambda r: r['horizon'])
        if not points:
            continue
        ax.plot([r['horizon'] for r in points],
            [r['mean_final_regret'] for r in points],
            label=label, linewidth=2)
    ax.set_xlabel('Time horizon n')
    ax.set_ylabel('Mean final cumulative pseudo-regret')
    ax.set_title(f'Increasing horizon ({repetitions} repetitions)')
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIRECTORY/'time_horizon_comparison.png', dpi=170)
    plt.close(fig)

    # A second plot isolates UCB and places log(n) on the horizontal axis.
    # An approximately straight trend is consistent with, but does not prove,
    # logarithmic expected regret on this fixed-gap instance.
    ucb = sorted([r for r in rows if r['algorithm'] == 'UCB'], key=lambda r: r['horizon'])
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot([np.log(r['horizon']) for r in ucb],
        [r['mean_final_regret'] for r in ucb],
        label='UCB', linewidth=2)
    '''ax.errorbar([np.log(r['horizon']) for r in ucb],
                [r['mean_final_regret'] for r in ucb],
                yerr=[1.96*r['standard_error'] for r in ucb],
                marker='o', capsize=3, label='UCB')
    for r in ucb:
        ax.annotate(f"n={r['horizon']}",
                    (np.log(r['horizon']), r['mean_final_regret']),
                    xytext=(4, 6), textcoords='offset points', fontsize=8)'''
    ax.set_xlabel('Natural logarithm of horizon: log(n)')
    ax.set_ylabel('Mean final cumulative pseudo-regret')
    ax.set_title('UCB regret versus log(n) (fixed Gaussian instance)')
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIRECTORY/'ucb_regret_vs_log_horizon.png', dpi=170)
    plt.close(fig)
    return rows

def main():
    means = np.asarray(true_means, dtype=float)
    if not np.all(np.isfinite(means)) or len(means) < 2:
        raise ValueError('Provide at least two finite arm means.')
    if any(m * len(means) > number_rounds or m < 1 for m in etc_m_value):
        raise ValueError('All ETC exploration lengths must have 1 <= m <= n/k.')
    generator = np.random.default_rng(seed)
    curves, finals, arm_fractions = batch_experiments(means, number_rounds, repetitions, etc_m_value, generator)

    print('\nETC EXPLORATION LENGTHS AND UCB COMPARISON EXPERIMENT')
    print('Hidden True Means:', means)
    print('Best arm index (0-based):', int(np.argmax(means)))
    print(f'Horizon={number_rounds}, repetitions={repetitions}, seed={seed}')
    print('\nAlgorithm         Mean regret     Std. error    Suboptimal fraction')
    
    rows = []
    for name, data in finals.items():
        avg = float(np.mean(data))
        se = float(np.std(data, ddof=1) / np.sqrt(repetitions))
        fraction = float(np.sum(arm_fractions[name][means < np.max(means)]))
        print(f'{name:17} {avg:10.3f} {se:14.3f} {fraction:19.3%}')
        rows.append({'algorithm': name, 'mean_final_regret': avg,
                        'standard_error': se, 'suboptimal_fraction': fraction,
                        **{f'arm_{i}_fraction': float(arm_fractions[name][i]) for i in range(len(means))}})
    with (OUTPUT_DIRECTORY / 'gaussian_results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    plt.figure(figsize=(10, 6))
    for name, curve in curves.items():
        plt.plot(np.arange(1, number_rounds + 1), curve, label=name, linewidth=1.7)
    plt.xlabel('Round t')
    plt.ylabel('Mean cumulative pseudo-regret')
    plt.title('Gaussian bandit: ETC exploration budgets vs UCB (20 repetitions)')
    plt.grid(True, alpha=.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / 'gaussian_regret_curves.png', dpi=170)
    plt.close()

    plt.figure(figsize=(10, 5))
    names = list(finals)
    values = [np.mean(finals[name]) for name in names]
    errors = [np.std(finals[name], ddof=1)/np.sqrt(repetitions) for name in names]
    plt.bar(names, values, yerr=1.96 * np.asarray(errors), capsize=4)
    plt.ylabel('Mean final pseudo-regret (95% normal-approx. CI)')
    plt.title('Regret at n=50000')
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIRECTORY / 'gaussian_final_regret.png', dpi=170)
    plt.close()

    compare_scenarios()
    compare_horizons()

    return rows

if __name__ == "__main__":
    main()