"""
Honours Project: Stochastic Bandits
ETC and UCB are implemented on a synthetic 1-subgaussian Gaussian bandit.
"""

import numpy as np
import matplotlib.pyplot as plt

# true mean reward for each arm original
# true_means = np.array([0.50, 0.45, 0.40, 0.35, 0.30])
true_means = np.array([0.90, 0.15, 0.80, 0.01, 0.50])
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

#---------------------------------------------------------------------------------------------------------------

# UCB implementation
def select_arm(pull_counts, empirical_means, n):
    n_arms = len(pull_counts)
    
    # UCB requires that each arm is pulled at least once before calculating the UCB scores. 
    # This showcases the optimism in the face of uncertainty principle.
    for i in range(n_arms):
        if pull_counts[i] == 0:
            return i

    # Defining the confidence level
    delta = 1.0 / (n ** 2)

    exploration_bonus = np.sqrt((2 * np.log(1 / delta)) / pull_counts)
    ucb_scores = empirical_means + exploration_bonus

    return np.argmax(ucb_scores)

def update_arm(pull_counts, empirical_means, chosen_arm, reward):
    pull_counts[chosen_arm] += 1
    num_times_pulled = pull_counts[chosen_arm]
    current_value = empirical_means[chosen_arm]
    
    # Incremental average update
    empirical_means[chosen_arm] = current_value + (reward - current_value) / num_times_pulled

def run_ucb(true_means, n):
    
    n_arms = len(true_means)
    
    pull_counts = np.zeros(n_arms)
    empirical_means = np.zeros(n_arms)
    
    optimal_mean = np.max(true_means)
    cumulative_regret = 0
    regret_history = []
    
    for t in range(n):

        chosen_arm = select_arm(pull_counts, empirical_means, n)
        reward = np.random.normal(loc=true_means[chosen_arm], scale=1.0)
        update_arm(pull_counts, empirical_means, chosen_arm, reward)
        
        # regret calculation
        step_regret = optimal_mean - true_means[chosen_arm]
        cumulative_regret += step_regret

        # for graphing purposes, this will show the cumulative regret at each time step
        regret_history.append(cumulative_regret)
        
    return pull_counts, empirical_means, regret_history

def main():
    random_number_generator = np.random.default_rng(seed)

    # experiments  
    final_counts, final_values, regret_history = run_ucb(true_means, number_rounds)

    print("Hidden True Means: ", true_means)
    print("UCB's Empirical Means: ", np.round(final_values, 3))
    print("Times Pulled:      ", final_counts)

    # graphing the cumulative regret for UCB
    plt.figure(figsize=(10, 5))
    plt.plot(regret_history, color='pink', label="UCB Algorithm")
    plt.title("Expected Regret ($R_n$) bounded by $\log(n)$")
    plt.xlabel("Rounds")
    plt.ylabel("Cumulative Regret")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()