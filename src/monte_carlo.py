"""
Monte-Carlo Control for Easy21
Implementation for RL Assignment Part 2

Algorithm:
- Initialize Q(s,a) = 0 for all state-action pairs
- Use epsilon-greedy exploration with epsilon_t = N0/(N0 + N(s_t))
- Use learning rate alpha_t = 1/N(s_t, a_t)
- Learn optimal policy through Monte-Carlo control
"""

import os
import sys
import numpy as np
from collections import defaultdict
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import pickle

# Add src directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))
from env import Easy21


class MonteCarloAgent:
    """Monte-Carlo Control Agent for Easy21"""

    def __init__(self, N0=100):
        """
        Initialize the agent.

        Args:
            N0: exploration constant (higher = more exploration)
        """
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

    def generate_episode(self):
        """
        Generate one episode using current policy.

        Returns:
            episode: list of (state, action, reward) tuples
        """
        episode = []
        state = self.env.reset()
        terminal = False

        while not terminal:
            action = self.get_action(state)
            next_state, reward, terminal = self.env.step(state, action)
            episode.append((state, action, reward))

            if not terminal:
                state = next_state

        return episode

    def update_q_values(self, episode):
        """
        Update Q-values using Monte-Carlo method.

        Args:
            episode: list of (state, action, reward) tuples
        """
        G = 0  # Return (no discounting, gamma=1)
        visited = set()  # For first-visit MC

        # Work backwards through episode
        for state, action, reward in reversed(episode):
            G = reward + G  # Since gamma=1, this is just G = reward + G

            # First-visit MC: only update first occurrence of (s,a)
            if (state, action) not in visited:
                visited.add((state, action))

                # Update counts
                self.N_sa[(state, action)] += 1
                self.N_s[state] += 1

                # Calculate learning rate
                alpha = 1.0 / self.N_sa[(state, action)]

                # Update Q-value: Q(s,a) <- Q(s,a) + alpha * (G - Q(s,a))
                self.Q[(state, action)] += alpha * (G - self.Q[(state, action)])

    def train(self, num_episodes=500000, verbose=True, log_interval=50000):
        """
        Train the agent using Monte-Carlo control.

        Args:
            num_episodes: number of episodes to train
            verbose: whether to print progress
            log_interval: how often to print progress

        Returns:
            Q: learned Q-values
        """
        for episode_num in range(num_episodes):
            # Generate episode
            episode = self.generate_episode()

            # Update Q-values
            self.update_q_values(episode)

            # Log progress
            if verbose and (episode_num + 1) % log_interval == 0:
                avg_value = self.get_average_value()
                print(f"Episode {episode_num + 1}/{num_episodes}, "
                      f"Avg V* = {avg_value:.4f}, "
                      f"States visited = {len(self.N_s)}")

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

    def get_average_value(self):
        """Calculate average value across all states"""
        V = self.get_value_function()
        if len(V) == 0:
            return 0.0
        return np.mean(list(V.values()))

    def get_policy(self):
        """
        Extract the optimal policy from Q-values.

        Returns:
            policy: dictionary mapping state -> action
        """
        policy = {}
        for dealer_card in range(1, 11):
            for player_sum in range(1, 22):
                state = (dealer_card, player_sum)
                q_hit = self.Q[(state, 'hit')]
                q_stick = self.Q[(state, 'stick')]
                policy[state] = 'hit' if q_hit >= q_stick else 'stick'
        return policy

    def save(self, filename='../results/monte_carlo_agent.pkl'):
        """Save the agent to a file"""
        # Create results directory if it doesn't exist
        os.makedirs(os.path.dirname(filename) if os.path.dirname(filename) else '.', exist_ok=True)

        data = {
            'Q': dict(self.Q),
            'N_sa': dict(self.N_sa),
            'N_s': dict(self.N_s),
            'N0': self.N0
        }
        with open(filename, 'wb') as f:
            pickle.dump(data, f)
        print(f"Agent saved to {filename}")

    def load(self, filename='../results/monte_carlo_agent.pkl'):
        """Load the agent from a file"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
        self.Q = defaultdict(float, data['Q'])
        self.N_sa = defaultdict(int, data['N_sa'])
        self.N_s = defaultdict(int, data['N_s'])
        self.N0 = data['N0']
        print(f"Agent loaded from {filename}")


def plot_value_function(V, title="Optimal Value Function V*(s)", filename=None):
    """
    Plot the value function as a 3D surface.

    Args:
        V: dictionary mapping state -> value
        title: plot title
        filename: if provided, save plot to this file
    """
    # Create grid
    dealer_range = range(1, 11)
    player_range = range(1, 22)

    X, Y = np.meshgrid(dealer_range, player_range)
    Z = np.zeros_like(X, dtype=float)

    # Fill in values
    for i, player_sum in enumerate(player_range):
        for j, dealer_card in enumerate(dealer_range):
            state = (dealer_card, player_sum)
            Z[i, j] = V.get(state, 0)

    # Create 3D plot
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection='3d')

    surf = ax.plot_surface(X, Y, Z, cmap='viridis',
                           linewidth=0, antialiased=True, alpha=0.9)

    ax.set_xlabel('Dealer Showing', fontsize=12)
    ax.set_ylabel('Player Sum', fontsize=12)
    ax.set_zlabel('Value', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')

    # Set better viewing angle
    ax.view_init(elev=30, azim=45)

    # Add colorbar
    fig.colorbar(surf, shrink=0.5, aspect=5)

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {filename}")

    plt.show()


def plot_policy(policy, filename=None):
    """
    Plot the optimal policy as a 2D grid.

    Args:
        policy: dictionary mapping state -> action
        filename: if provided, save plot to this file
    """
    # Create grid (1=hit, 0=stick)
    dealer_range = range(1, 11)
    player_range = range(1, 22)

    policy_grid = np.zeros((21, 10))

    for i, player_sum in enumerate(player_range):
        for j, dealer_card in enumerate(dealer_range):
            state = (dealer_card, player_sum)
            policy_grid[i, j] = 1 if policy.get(state) == 'hit' else 0

    # Create plot
    fig, ax = plt.subplots(figsize=(10, 12))

    im = ax.imshow(policy_grid, cmap='RdYlGn', aspect='auto',
                   origin='lower', vmin=0, vmax=1)

    # Set ticks
    ax.set_xticks(range(10))
    ax.set_yticks(range(21))
    ax.set_xticklabels(range(1, 11))
    ax.set_yticklabels(range(1, 22))

    ax.set_xlabel('Dealer Showing', fontsize=12)
    ax.set_ylabel('Player Sum', fontsize=12)
    ax.set_title('Optimal Policy (Green=Stick, Red=Hit)',
                 fontsize=14, fontweight='bold')

    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(['Stick', 'Hit'])

    if filename:
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Policy plot saved to {filename}")

    plt.show()


def analyze_results(agent):
    """
    Analyze and print statistics about the learned policy.

    Args:
        agent: trained MonteCarloAgent
    """
    print("\n" + "="*60)
    print("ANALYSIS OF LEARNED POLICY")
    print("="*60)

    V = agent.get_value_function()
    policy = agent.get_policy()

    # Overall statistics
    print(f"\nTotal states visited: {len(agent.N_s)}")
    print(f"Average V*: {np.mean(list(V.values())):.4f}")
    print(f"Max V*: {np.max(list(V.values())):.4f}")
    print(f"Min V*: {np.min(list(V.values())):.4f}")

    # Most visited states
    print("\nTop 10 most visited states:")
    sorted_states = sorted(agent.N_s.items(), key=lambda x: x[1], reverse=True)
    for i, (state, count) in enumerate(sorted_states[:10]):
        value = V[state]
        action = policy[state]
        print(f"{i+1}. {state}: visited {count} times, V*={value:.4f}, π*={action}")

    # Best and worst states
    print("\nBest states (highest V*):")
    sorted_by_value = sorted(V.items(), key=lambda x: x[1], reverse=True)
    for i, (state, value) in enumerate(sorted_by_value[:5]):
        action = policy[state]
        print(f"{i+1}. {state}: V*={value:.4f}, π*={action}")

    print("\nWorst states (lowest V*):")
    for i, (state, value) in enumerate(sorted_by_value[-5:]):
        action = policy[state]
        print(f"{i+1}. {state}: V*={value:.4f}, π*={action}")

    # Policy summary
    hit_count = sum(1 for a in policy.values() if a == 'hit')
    stick_count = sum(1 for a in policy.values() if a == 'stick')
    print(f"\nPolicy summary:")
    print(f"Hit: {hit_count}/210 states ({hit_count/210*100:.1f}%)")
    print(f"Stick: {stick_count}/210 states ({stick_count/210*100:.1f}%)")


def main():
    """Main function to run Monte-Carlo control"""
    print("="*60)
    print("MONTE-CARLO CONTROL FOR EASY21")
    print("="*60)

    # Create and train agent
    print("\nTraining agent with Monte-Carlo control...")
    print("Parameters: N0=100, Episodes=500000")
    print()

    agent = MonteCarloAgent(N0=100)
    agent.train(num_episodes=500000, verbose=True, log_interval=50000)

    print("\n" + "="*60)
    print("Training complete!")
    print("="*60)

    # Get results
    V = agent.get_value_function()
    policy = agent.get_policy()

    # Analyze results
    analyze_results(agent)

    # Save agent
    agent.save('../results/monte_carlo_agent.pkl')

    # Plot value function
    print("\nGenerating value function plot...")
    plot_value_function(V,
                       title="Optimal Value Function V*(s) - Monte-Carlo Control",
                       filename="../results/value_function_mc.png")

    # Plot policy
    print("\nGenerating policy plot...")
    plot_policy(policy, filename="../results/policy_mc.png")

    print("\n" + "="*60)
    print("Part 2 Complete! ✓")
    print("="*60)

    return agent, V, policy


if __name__ == '__main__':
    agent, V, policy = main()
