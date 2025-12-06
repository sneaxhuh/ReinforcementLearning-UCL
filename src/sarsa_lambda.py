"""
Sarsa(lambda) for Easy21
Implementation for RL Assignment Part 3

Algorithm:
- Temporal Difference learning with eligibility traces
- Lambda parameter controls trade-off between TD and MC
- Same exploration and learning rate schedules as Part 2
- Compare with Monte-Carlo results from Part 2
"""

import os
import sys
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
import pickle

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from env import Easy21


class SarsaLambdaAgent:
    """Sarsa(lambda) Agent for Easy21"""

    def __init__(self, lambd=0.0, N0=100):
        """
        Initialize the agent.

        Args:
            lambd: lambda parameter for eligibility traces (0 to 1)
                   lambda=0 -> Sarsa (pure TD)
                   lambda=1 -> Monte-Carlo
            N0: exploration constant
        """
        self.lambd = lambd
        self.N0 = N0
        self.Q = defaultdict(float)  # Q(s,a) values
        self.N_sa = defaultdict(int)  # Visit count for (state, action)
        self.N_s = defaultdict(int)   # Visit count for state
        self.env = Easy21()

    def get_epsilon(self, state):
        """
        Calculate epsilon for epsilon-greedy policy.

        Args:
            state: current state

        Returns:
            epsilon: exploration rate
        """
        return self.N0 / (self.N0 + self.N_s[state])

    def get_action(self, state):
        """
        Select action using epsilon-greedy policy.

        Args:
            state: current state

        Returns:
            action: 'hit' or 'stick'
        """
        epsilon = self.get_epsilon(state)

        # Explore with probability epsilon
        if np.random.random() < epsilon:
            return np.random.choice(['hit', 'stick'])
        else:
            # Exploit: choose action with highest Q-value
            q_hit = self.Q[(state, 'hit')]
            q_stick = self.Q[(state, 'stick')]
            return 'hit' if q_hit >= q_stick else 'stick'

    def run_episode(self):
        """
        Run one episode using Sarsa(lambda) with eligibility traces.

        Returns:
            None (updates Q-values in place)
        """
        # Initialize eligibility traces
        E = defaultdict(float)  # Eligibility trace for each (s,a)

        # Initialize state and action
        state = self.env.reset()
        action = self.get_action(state)
        terminal = False

        while not terminal:
            # Take action, observe next state and reward
            next_state, reward, terminal = self.env.step(state, action)

            # Update visit counts
            self.N_sa[(state, action)] += 1
            self.N_s[state] += 1

            # Choose next action (for Sarsa)
            if not terminal:
                next_action = self.get_action(next_state)
            else:
                next_action = None

            # Calculate learning rate
            alpha = 1.0 / self.N_sa[(state, action)]

            # Calculate TD error
            if not terminal:
                delta = reward + self.Q[(next_state, next_action)] - self.Q[(state, action)]
            else:
                delta = reward - self.Q[(state, action)]  # No next Q-value at terminal

            # Update eligibility trace for current state-action
            E[(state, action)] += 1.0

            # Update all Q-values and eligibility traces
            # We only update (s,a) pairs that have been visited in this episode (E > 0)
            for (s, a) in list(E.keys()):
                if E[(s, a)] > 0:
                    # Update Q-value
                    self.Q[(s, a)] += alpha * delta * E[(s, a)]

                    # Decay eligibility trace
                    E[(s, a)] *= self.lambd  # gamma=1, so no gamma here

                    # Remove trace if it's too small (for efficiency)
                    if E[(s, a)] < 1e-10:
                        del E[(s, a)]

            # Move to next state and action
            if not terminal:
                state = next_state
                action = next_action

    def train(self, num_episodes=1000, verbose=False):
        """
        Train the agent using Sarsa(lambda).

        Args:
            num_episodes: number of episodes to train
            verbose: whether to print progress

        Returns:
            Q: learned Q-values
        """
        for episode_num in range(num_episodes):
            self.run_episode()

            if verbose and (episode_num + 1) % 100 == 0:
                print(f"Episode {episode_num + 1}/{num_episodes}")

        return self.Q

    def get_value_function(self):
        """
        Compute V*(s) = max_a Q*(s,a) for all states.

        Returns:
            V: dictionary mapping state -> value
        """
        V = {}
        for dealer_card in range(1, 11):
            for player_sum in range(1, 22):
                state = (dealer_card, player_sum)
                V[state] = max(
                    self.Q[(state, 'hit')],
                    self.Q[(state, 'stick')]
                )
        return V


def compute_mse(Q1, Q2):
    """
    Compute mean squared error between two Q-value functions.

    Args:
        Q1: first Q-value dictionary
        Q2: second Q-value dictionary (reference/true values)

    Returns:
        mse: mean squared error
    """
    mse = 0.0
    count = 0

    # Iterate over all possible state-action pairs
    for dealer_card in range(1, 11):
        for player_sum in range(1, 22):
            for action in ['hit', 'stick']:
                state = (dealer_card, player_sum)
                q1 = Q1.get((state, action), 0.0)
                q2 = Q2.get((state, action), 0.0)
                mse += (q1 - q2) ** 2
                count += 1

    return mse / count if count > 0 else 0.0


def experiment_lambda_comparison(Q_true, num_episodes=1000, num_runs=10):
    """
    Run Sarsa(lambda) for different lambda values and compute MSE.

    Args:
        Q_true: true Q-values from Monte-Carlo (Part 2)
        num_episodes: episodes per run
        num_runs: number of independent runs to average over

    Returns:
        lambda_values: list of lambda values tested
        mse_values: average MSE for each lambda
        learning_curves: dict of learning curves for lambda=0 and lambda=1
    """
    lambda_values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    mse_results = {lam: [] for lam in lambda_values}
    learning_curves = {0.0: [], 1.0: []}

    print("="*60)
    print("SARSA(LAMBDA) EXPERIMENT")
    print("="*60)
    print(f"Lambda values: {lambda_values}")
    print(f"Episodes per run: {num_episodes}")
    print(f"Number of runs: {num_runs}")
    print()

    for lambd in lambda_values:
        print(f"\nTesting lambda = {lambd:.1f}")

        for run in range(num_runs):
            # Create agent
            agent = SarsaLambdaAgent(lambd=lambd, N0=100)

            # For lambda=0 and lambda=1, track learning curve
            if lambd in [0.0, 1.0]:
                episode_mses = []
                for ep in range(num_episodes):
                    agent.run_episode()

                    # Compute MSE every 10 episodes
                    if (ep + 1) % 10 == 0:
                        mse = compute_mse(agent.Q, Q_true)
                        episode_mses.append(mse)

                learning_curves[lambd].append(episode_mses)
            else:
                # Just train without tracking
                agent.train(num_episodes, verbose=False)

            # Compute final MSE
            final_mse = compute_mse(agent.Q, Q_true)
            mse_results[lambd].append(final_mse)

            if (run + 1) % 5 == 0:
                print(f"  Run {run + 1}/{num_runs} complete")

    # Average results
    avg_mse = [np.mean(mse_results[lam]) for lam in lambda_values]

    # Average learning curves
    avg_learning_curves = {}
    for lambd in [0.0, 1.0]:
        curves = np.array(learning_curves[lambd])  # Shape: (num_runs, num_points)
        avg_learning_curves[lambd] = np.mean(curves, axis=0)

    return lambda_values, avg_mse, avg_learning_curves


def plot_mse_vs_lambda(lambda_values, mse_values, filename=None):
    """
    Plot MSE vs lambda.

    Args:
        lambda_values: list of lambda values
        mse_values: corresponding MSE values
        filename: if provided, save plot to this file
    """
    plt.figure(figsize=(10, 6))

    plt.plot(lambda_values, mse_values, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Lambda', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('Sarsa(λ): MSE vs Lambda (averaged over runs)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Annotate best lambda
    best_idx = np.argmin(mse_values)
    best_lambda = lambda_values[best_idx]
    best_mse = mse_values[best_idx]
    plt.annotate(f'Best: λ={best_lambda:.1f}\nMSE={best_mse:.4f}',
                xy=(best_lambda, best_mse),
                xytext=(best_lambda + 0.15, best_mse + 0.02),
                arrowprops=dict(arrowstyle='->', color='red'),
                fontsize=10, color='red')

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")

    plt.show()


def plot_learning_curves(learning_curves, filename=None):
    """
    Plot learning curves for lambda=0 and lambda=1.

    Args:
        learning_curves: dict with keys 0.0 and 1.0, values are MSE over episodes
        filename: if provided, save plot to this file
    """
    plt.figure(figsize=(10, 6))

    episodes = np.arange(1, len(learning_curves[0.0]) + 1) * 10  # Episodes (every 10)

    plt.plot(episodes, learning_curves[0.0], label='λ=0 (Sarsa)', linewidth=2)
    plt.plot(episodes, learning_curves[1.0], label='λ=1 (MC)', linewidth=2)

    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('Learning Curves: Sarsa(λ=0) vs Sarsa(λ=1)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Learning curves saved to {filename}")

    plt.show()


def load_monte_carlo_Q(filename='../results/monte_carlo_agent.pkl'):
    """
    Load Q-values from Monte-Carlo agent (Part 2).

    Args:
        filename: pickle file from Part 2

    Returns:
        Q: dictionary of Q-values
    """
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        Q = defaultdict(float, data['Q'])
        print(f"Loaded Monte-Carlo Q-values from {filename}")
        return Q
    except FileNotFoundError:
        print(f"ERROR: {filename} not found!")
        print("Please run monte_carlo.py (Part 2) first to generate reference Q-values.")
        return None


def main():
    """Main function to run Sarsa(lambda) experiments"""
    print("="*60)
    print("SARSA(LAMBDA) FOR EASY21 - PART 3")
    print("="*60)

    # Load true Q-values from Monte-Carlo (Part 2)
    print("\nLoading Monte-Carlo Q-values as reference...")
    Q_true = load_monte_carlo_Q('../results/monte_carlo_agent.pkl')

    if Q_true is None:
        print("\nPlease run Part 2 first:")
        print("  python3 monte_carlo.py")
        return

    print(f"Reference Q-values loaded: {len(Q_true)} state-action pairs")

    # Run experiments
    print("\nRunning Sarsa(lambda) experiments...")
    print("This may take a few minutes...\n")

    lambda_values, mse_values, learning_curves = experiment_lambda_comparison(
        Q_true,
        num_episodes=1000,
        num_runs=10
    )

    # Print results
    print("\n" + "="*60)
    print("RESULTS")
    print("="*60)
    print("\nMSE for different lambda values:")
    for lam, mse in zip(lambda_values, mse_values):
        print(f"  λ={lam:.1f}: MSE={mse:.6f}")

    best_idx = np.argmin(mse_values)
    print(f"\nBest lambda: {lambda_values[best_idx]:.1f} (MSE={mse_values[best_idx]:.6f})")

    # Plot MSE vs lambda
    print("\nGenerating MSE vs Lambda plot...")
    plot_mse_vs_lambda(lambda_values, mse_values, filename='../results/mse_vs_lambda.png')

    # Plot learning curves
    print("\nGenerating learning curves...")
    plot_learning_curves(learning_curves, filename='../results/learning_curves.png')

    # Save results
    results = {
        'lambda_values': lambda_values,
        'mse_values': mse_values,
        'learning_curves': learning_curves
    }
    os.makedirs('../results', exist_ok=True)
    with open('../results/sarsa_lambda_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nResults saved to ../results/sarsa_lambda_results.pkl")

    print("\n" + "="*60)
    print("Part 3 Complete! ✓")
    print("="*60)

    return lambda_values, mse_values, learning_curves


if __name__ == '__main__':
    main()
