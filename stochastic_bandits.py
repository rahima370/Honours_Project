"""
Honours Project: Stochastic Bandits
ETC and UCB are implemented on a synthetic 1-subgaussian Gaussian bandit.
"""

import numpy as np
import matplotlib.pyplot as plt

# true mean reward for each arm
true_means = np.array([0.50, 0.45, 0.40, 0.35, 0.30])
# number of rounds
number_rounds = 5000
# number of times an entire experiment will be repeated
repetitions = 500 
# The numbers represent different choices of the exploration length m for ETC
etc_m_value = [50, 100, 250, 500, 1000]
# This controls the random number generator. It makes the random sequence reproducible.
seed = 42 


# ETC implementation
def run_etc(means, n, m, random_number_generator):
    means = np.asarray(means,dtype=float)
    k = len(means)
    sums = np.zeros(k,dtype=float)
    counts = np.zeros(k, dtype=int)
    cumulative_regret = np.zeros(n,dtype=float)
    regret = 0.0
    max_mean = float(np.max(means))

    for i in range(n):
        # Exploration
        if i < m * k:
            arm = i % k
        else:
            # Commitment
            arm = int(np.argmax(sums/counts))

        # Reward for each selected arm
        reward = random_number_generator.normal(loc=means[arm],scale=1.0)
        sums[arm] += reward
        counts[arm] += 1

        # The pseudo-regret uses expected means
        regret += max_mean - means[arm]
        cumulative_regret[i] = regret

    return cumulative_regret

# UCB implementation
# run_ucb() function



def main():
    random_number_generator = np.random.default_rng(seed)

    # experiments


if __name__ == "__main__":
    main()