"""
Linear Function Approximation with Sarsa(lambda) for Easy21
Implementation for RL Assignment Part 4

Features:
- Binary feature vector with coarse coding
- 3 x 6 x 2 = 36 features (dealer intervals, player intervals, actions)
- Linear approximation: Q(s,a) = phi(s,a)^T * theta
- Constant epsilon = 0.05, constant alpha = 0.01
- Compare with tabular methods from Part 2 and 3
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import pickle
from collections import defaultdict

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from env import Easy21


class LinearFunctionApproximation:
    """Linear function approximation using coarse coding for Easy21"""

    def __init__(self):
        """Initialize feature representation"""
        # Define cuboid intervals for coarse coding
        self.dealer_intervals = [[1, 4], [4, 7], [7, 10]]
        self.player_intervals = [[1, 6], [4, 9], [7, 12], [10, 15], [13, 18], [16, 21]]
        self.actions = ['hit', 'stick']

        # Total features: 3 dealer x 6 player x 2 actions = 36
        self.num_features = len(self.dealer_intervals) * len(self.player_intervals) * len(self.actions)

        print(f"Feature space initialized:")
        print(f"  Dealer intervals: {self.dealer_intervals}")
        print(f"  Player intervals: {self.player_intervals}")
        print(f"  Actions: {self.actions}")
        print(f"  Total features: {self.num_features}")

    def get_feature_vector(self, state, action):
        """
        Compute binary feature vector phi(s,a).

        Args:
            state: tuple (dealer_card, player_sum)
            action: 'hit' or 'stick'

        Returns:
            phi: binary feature vector of length 36
        """
        dealer_card, player_sum = state
        phi = np.zeros(self.num_features)

        feature_idx = 0

        # Iterate over all feature combinations
        for dealer_interval in self.dealer_intervals:
            for player_interval in self.player_intervals:
                for a in self.actions:
                    # Check if (state, action) lies within this cuboid
                    dealer_match = dealer_interval[0] <= dealer_card <= dealer_interval[1]
                    player_match = player_interval[0] <= player_sum <= player_interval[1]
                    action_match = (a == action)

                    # Set feature to 1 if all conditions match
                    if dealer_match and player_match and action_match:
                        phi[feature_idx] = 1.0

                    feature_idx += 1

        return phi

    def visualize_features(self, state, action):
        """
        Visualize which features are active for a given state-action pair.
        Useful for debugging.
        """
        phi = self.get_feature_vector(state, action)
        active_features = np.where(phi == 1.0)[0]

        print(f"\nState: {state}, Action: {action}")
        print(f"Active features: {active_features}")
        print(f"Total active: {len(active_features)}")

        # Decode features
        for idx in active_features:
            dealer_idx = idx // (len(self.player_intervals) * len(self.actions))
            remainder = idx % (len(self.player_intervals) * len(self.actions))
            player_idx = remainder // len(self.actions)
            action_idx = remainder % len(self.actions)

            dealer_range = self.dealer_intervals[dealer_idx]
            player_range = self.player_intervals[player_idx]
            action_name = self.actions[action_idx]

            print(f"  Feature {idx}: dealer in {dealer_range}, "
                  f"player in {player_range}, action={action_name}")


class SarsaLambdaFA:
    """Sarsa(lambda) with Linear Function Approximation"""

    def __init__(self, lambd=0.0, alpha=0.01, epsilon=0.05):
        """
        Initialize the agent.

        Args:
            lambd: lambda parameter for eligibility traces
            alpha: constant learning rate (0.01 in assignment)
            epsilon: constant exploration rate (0.05 in assignment)
        """
        self.lambd = lambd
        self.alpha = alpha  # Constant learning rate
        self.epsilon = epsilon  # Constant exploration rate

        self.feature_extractor = LinearFunctionApproximation()
        self.num_features = self.feature_extractor.num_features

        # Weight vector theta (36 dimensions)
        self.theta = np.zeros(self.num_features)

        self.env = Easy21()

    def get_q_value(self, state, action):
        """
        Compute Q(s,a) = phi(s,a)^T * theta.

        Args:
            state: tuple (dealer_card, player_sum)
            action: 'hit' or 'stick'

        Returns:
            q_value: scalar Q-value
        """
        phi = self.feature_extractor.get_feature_vector(state, action)
        return np.dot(phi, self.theta)

    def get_action(self, state):
        """
        Select action using epsilon-greedy policy (constant epsilon).

        Args:
            state: current state

        Returns:
            action: 'hit' or 'stick'
        """
        # Explore with probability epsilon
        if np.random.random() < self.epsilon:
            return np.random.choice(['hit', 'stick'])
        else:
            # Exploit: choose action with highest Q-value
            q_hit = self.get_q_value(state, 'hit')
            q_stick = self.get_q_value(state, 'stick')
            return 'hit' if q_hit >= q_stick else 'stick'

    def run_episode(self):
        """
        Run one episode using Sarsa(lambda) with function approximation.

        Returns:
            None (updates theta in place)
        """
        # Initialize eligibility traces (for theta vector)
        E = np.zeros(self.num_features)

        # Initialize state and action
        state = self.env.reset()
        action = self.get_action(state)
        terminal = False

        while not terminal:
            # Get feature vector for current state-action
            phi = self.feature_extractor.get_feature_vector(state, action)

            # Take action, observe next state and reward
            next_state, reward, terminal = self.env.step(state, action)

            # Choose next action (for Sarsa)
            if not terminal:
                next_action = self.get_action(next_state)
            else:
                next_action = None

            # Calculate Q-values
            q_current = np.dot(phi, self.theta)

            if not terminal:
                phi_next = self.feature_extractor.get_feature_vector(next_state, next_action)
                q_next = np.dot(phi_next, self.theta)
            else:
                q_next = 0.0  # No next Q-value at terminal

            # Calculate TD error
            delta = reward + q_next - q_current  # gamma=1

            # Update eligibility trace
            E = E + phi  # Accumulating traces

            # Update weights: theta <- theta + alpha * delta * E
            self.theta += self.alpha * delta * E

            # Decay eligibility trace: E <- lambda * E
            E = self.lambd * E  # gamma=1, so no gamma here

            # Move to next state and action
            if not terminal:
                state = next_state
                action = next_action

    def train(self, num_episodes=1000, verbose=False):
        """
        Train the agent.

        Args:
            num_episodes: number of episodes to train
            verbose: whether to print progress

        Returns:
            theta: learned weight vector
        """
        for episode_num in range(num_episodes):
            self.run_episode()

            if verbose and (episode_num + 1) % 100 == 0:
                print(f"Episode {episode_num + 1}/{num_episodes}")

        return self.theta

    def get_Q_dict(self):
        """
        Convert learned function to Q-value dictionary (for comparison).

        Returns:
            Q: dictionary mapping (state, action) -> Q-value
        """
        Q = {}
        for dealer_card in range(1, 11):
            for player_sum in range(1, 22):
                for action in ['hit', 'stick']:
                    state = (dealer_card, player_sum)
                    Q[(state, action)] = self.get_q_value(state, action)
        return Q

    def get_value_function(self):
        """
        Compute V*(s) = max_a Q(s,a) for all states.

        Returns:
            V: dictionary mapping state -> value
        """
        V = {}
        for dealer_card in range(1, 11):
            for player_sum in range(1, 22):
                state = (dealer_card, player_sum)
                V[state] = max(
                    self.get_q_value(state, 'hit'),
                    self.get_q_value(state, 'stick')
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


def experiment_lambda_comparison_fa(Q_true, num_episodes=1000, num_runs=10):
    """
    Run Sarsa(lambda) with function approximation for different lambda values.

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
    print("SARSA(LAMBDA) WITH FUNCTION APPROXIMATION")
    print("="*60)
    print(f"Lambda values: {lambda_values}")
    print(f"Episodes per run: {num_episodes}")
    print(f"Number of runs: {num_runs}")
    print(f"Alpha (learning rate): 0.01 (constant)")
    print(f"Epsilon (exploration): 0.05 (constant)")
    print()

    for lambd in lambda_values:
        print(f"\nTesting lambda = {lambd:.1f}")

        for run in range(num_runs):
            # Create agent
            agent = SarsaLambdaFA(lambd=lambd, alpha=0.01, epsilon=0.05)

            # For lambda=0 and lambda=1, track learning curve
            if lambd in [0.0, 1.0]:
                episode_mses = []
                for ep in range(num_episodes):
                    agent.run_episode()

                    # Compute MSE every 10 episodes
                    if (ep + 1) % 10 == 0:
                        Q_approx = agent.get_Q_dict()
                        mse = compute_mse(Q_approx, Q_true)
                        episode_mses.append(mse)

                learning_curves[lambd].append(episode_mses)
            else:
                # Just train without tracking
                agent.train(num_episodes, verbose=False)

            # Compute final MSE
            Q_approx = agent.get_Q_dict()
            final_mse = compute_mse(Q_approx, Q_true)
            mse_results[lambd].append(final_mse)

            if (run + 1) % 5 == 0:
                print(f"  Run {run + 1}/{num_runs} complete")

    # Average results
    avg_mse = [np.mean(mse_results[lam]) for lam in lambda_values]

    # Average learning curves
    avg_learning_curves = {}
    for lambd in [0.0, 1.0]:
        curves = np.array(learning_curves[lambd])
        avg_learning_curves[lambd] = np.mean(curves, axis=0)

    return lambda_values, avg_mse, avg_learning_curves


def plot_mse_vs_lambda(lambda_values, mse_values, filename=None):
    """Plot MSE vs lambda for function approximation"""
    plt.figure(figsize=(10, 6))

    plt.plot(lambda_values, mse_values, 'o-', linewidth=2, markersize=8, color='green')
    plt.xlabel('Lambda', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('Function Approximation: MSE vs Lambda', fontsize=14, fontweight='bold')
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
    """Plot learning curves for lambda=0 and lambda=1 with function approximation"""
    plt.figure(figsize=(10, 6))

    episodes = np.arange(1, len(learning_curves[0.0]) + 1) * 10

    plt.plot(episodes, learning_curves[0.0], label='λ=0 (Sarsa)', linewidth=2, color='blue')
    plt.plot(episodes, learning_curves[1.0], label='λ=1 (MC)', linewidth=2, color='orange')

    plt.xlabel('Episode', fontsize=12)
    plt.ylabel('Mean Squared Error', fontsize=12)
    plt.title('Function Approximation: Learning Curves', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Learning curves saved to {filename}")

    plt.show()


def load_monte_carlo_Q(filename='../results/monte_carlo_agent.pkl'):
    """Load Q-values from Monte-Carlo agent (Part 2)"""
    try:
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        from collections import defaultdict
        Q = defaultdict(float, data['Q'])
        print(f"Loaded Monte-Carlo Q-values from {filename}")
        return Q
    except FileNotFoundError:
        print(f"ERROR: {filename} not found!")
        print("Please run monte_carlo.py (Part 2) first.")
        return None


def test_features():
    """Test the feature extraction"""
    print("="*60)
    print("TESTING FEATURE EXTRACTION")
    print("="*60)

    fa = LinearFunctionApproximation()

    # Test a few state-action pairs
    test_cases = [
        ((5, 15), 'hit'),
        ((7, 18), 'stick'),
        ((1, 1), 'hit'),
        ((10, 21), 'stick'),
    ]

    for state, action in test_cases:
        fa.visualize_features(state, action)

    print("\n" + "="*60)
    print("Feature extraction test complete!")
    print("="*60)


def main():
    """Main function to run function approximation experiments"""
    print("="*60)
    print("LINEAR FUNCTION APPROXIMATION - PART 4")
    print("="*60)

    # Test feature extraction first
    print("\nStep 1: Testing feature extraction...")
    test_features()

    # Load true Q-values from Monte-Carlo (Part 2)
    print("\n\nStep 2: Loading Monte-Carlo Q-values as reference...")
    Q_true = load_monte_carlo_Q('../results/monte_carlo_agent.pkl')

    if Q_true is None:
        print("\nPlease run Part 2 first:")
        print("  python3 monte_carlo.py")
        return

    print(f"Reference Q-values loaded: {len(Q_true)} state-action pairs")

    # Run experiments
    print("\n\nStep 3: Running function approximation experiments...")
    print("This may take a few minutes...\n")

    lambda_values, mse_values, learning_curves = experiment_lambda_comparison_fa(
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
    plot_mse_vs_lambda(lambda_values, mse_values, filename='../results/mse_vs_lambda_fa.png')

    # Plot learning curves
    print("\nGenerating learning curves...")
    plot_learning_curves(learning_curves, filename='../results/learning_curves_fa.png')

    # Save results
    results = {
        'lambda_values': lambda_values,
        'mse_values': mse_values,
        'learning_curves': learning_curves
    }
    os.makedirs('../results', exist_ok=True)
    with open('../results/function_approx_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    print("\nResults saved to ../results/function_approx_results.pkl")

    print("\n" + "="*60)
    print("Part 4 Complete! ✓")
    print("="*60)

    return lambda_values, mse_values, learning_curves


if __name__ == '__main__':
    main()
