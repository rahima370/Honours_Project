"""
Honours Project: Stochastic Bandits
ETC and UCB are implemented on a synthetic 1-subgaussian Gaussian bandit.
"""

import numpy as np
import matplotlib.pyplot as plt

# true mean reward for each arm
true_means = np.array([0.50, 0.45, 0.40, 0.35, 0.30])
# number of rounds
n = 5000
# number of times an entire experiment will be repeated
repetitions = 500 
# The numbers represent different choices of the exploration length m for ETC
etc_m_value = [50, 100, 250, 500, 1000]
# This controls the random number generator. It makes the random sequence reproducible.
seed = 42 


# ETC implementation
def run_etc(means, n, m, random_num_generator):
    k = len(means)
    sums = np.zeros(k)
    counts = np.zeros(k, dtype=int)
    cumulative_regret = np.zeros(n)
    regret = 0.0

    # calculations will be added here

    return cumulative_regret


# UCB implementation
# run_ucb() function



def main():
    random_num_generator = np.random.default_rng(seed)

    # experiments


if __name__ == "__main__":
    main()