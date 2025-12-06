# Easy21 - Reinforcement Learning Assignment

A complete implementation of the Easy21 card game and various reinforcement learning algorithms including Monte-Carlo Control, Sarsa(λ), and Linear Function Approximation.

## Overview

This project implements solutions to the Easy21 assignment from David Silver's UCL Reinforcement Learning course. Easy21 is a simplified Blackjack-like card game designed to demonstrate fundamental RL concepts.

## Project Structure

```
ReinforcementLearning-UCL/
├── src/                          # Source code
│   ├── env.py                    # Easy21 game environment
│   ├── monte_carlo.py            # Monte-Carlo Control (Part 2)
│   ├── sarsa_lambda.py           # Sarsa(λ) with eligibility traces (Part 3)
│   └── function_approx.py        # Linear function approximation (Part 4)
├── results/                      # Generated plots and saved models
│   ├── value_function_mc.png     # Optimal value function (3D surface)
│   ├── policy_mc.png             # Optimal policy visualization
│   ├── mse_vs_lambda.png         # MSE comparison for different λ values
│   ├── learning_curves.png       # Learning curves for λ=0 and λ=1
│   ├── mse_vs_lambda_fa.png      # MSE with function approximation
│   └── *.pkl                     # Saved Q-values and results
├── docs/                         # Documentation
│   └── part5_discussion.md       # Analysis and discussion (Part 5)
├── easy21-assignment.pdf         # Original assignment specification
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

## Game Rules: Easy21

- **Deck**: Infinite deck with replacement
- **Cards**: Values 1-10 (uniform), Colors: Black (probability 2/3) or Red (1/3)
- **Card effects**: Black cards add to sum, Red cards subtract
- **Initial state**: Both player and dealer start with one black card (value 1-10)
- **Actions**: Hit (draw another card) or Stick (stop and let dealer play)
- **Bust**: Sum > 21 or < 1 results in immediate loss (reward = -1)
- **Dealer policy**: Hits if sum < 17, sticks if sum ≥ 17
- **Rewards**: Win = +1, Loss = -1, Draw = 0
- **Discount factor**: γ = 1 (no discounting)

## Implementations

### Part 1: Easy21 Environment

Implementation of the game environment with proper state transitions and reward structure.

**Key Features:**
- State representation: `(dealer_showing, player_sum)`
- Actions: `'hit'` or `'stick'`
- Efficient card drawing with correct probability distributions
- Complete dealer simulation when player sticks

**Run environment tests:**
```bash
python src/env.py
```

### Part 2: Monte-Carlo Control

Tabular Monte-Carlo control using ε-greedy exploration.

**Algorithm:**
- First-visit Monte-Carlo updates
- Learning rate: α = 1/N(s,a)
- Exploration rate: ε = N₀/(N₀ + N(s)) where N₀ = 100
- Training episodes: 500,000

**Run:**
```bash
python src/monte_carlo.py
```

**Outputs:**
- Optimal value function V*(s) as 3D surface plot
- Optimal policy π*(s) as 2D heatmap
- Saved Q-values for use in Parts 3 and 4

### Part 3: Sarsa(λ) with Eligibility Traces

Temporal difference learning with eligibility traces, comparing different λ values.

**Algorithm:**
- Sarsa(λ) with accumulating eligibility traces
- Same exploration/learning schedules as Part 2
- Lambda values tested: {0.0, 0.1, 0.2, ..., 1.0}
- 10 independent runs, 1000 episodes each

**Run:**
```bash
python src/sarsa_lambda.py
```

**Outputs:**
- MSE vs λ plot (comparison against Monte-Carlo Q-values)
- Learning curves for λ=0 (pure TD) and λ=1 (pure MC)

**Key Insights:**
- λ=0: Sarsa (one-step TD, low variance, some bias)
- λ=1: Monte-Carlo (high variance, unbiased)
- Intermediate λ: Best trade-off, typically λ ∈ [0.3, 0.6]

### Part 4: Linear Function Approximation

Sarsa(λ) with linear function approximation using coarse coding.

**Feature Representation:**
- 36 binary features from overlapping cuboid intervals
- Dealer intervals: [1,4], [4,7], [7,10] (3 intervals)
- Player intervals: [1,6], [4,9], [7,12], [10,15], [13,18], [16,21] (6 intervals)
- Total: 3 × 6 × 2 actions = 36 features

**Hyperparameters:**
- Learning rate: α = 0.01 (constant)
- Exploration rate: ε = 0.05 (constant)
- Lambda values tested: {0.0, 0.1, 0.2, ..., 1.0}

**Run:**
```bash
python src/function_approx.py
```

**Outputs:**
- MSE vs λ plot with function approximation
- Comparison with tabular methods

**Key Insights:**
- Function approximation achieves higher MSE than tabular (expected)
- Easy21's small state space (210 states) doesn't require generalization
- Demonstrates scaling principles for larger problems

### Part 5: Discussion and Analysis

Comprehensive analysis of the different methods and their trade-offs.

**Topics Covered:**
1. Bootstrapping in Easy21: Pros and Cons
2. Bootstrapping effectiveness: Blackjack vs Easy21
3. Function approximation: Benefits and limitations
4. Improvements to the function approximator

**Read the full discussion:**
```bash
cat docs/part5_discussion.md
```

## Installation

### Prerequisites
- Python 3.7+
- pip

### Setup

1. Clone the repository:
```bash
git clone https://github.com/yourusername/ReinforcementLearning-UCL.git
cd ReinforcementLearning-UCL
```

2. Create a virtual environment (recommended):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Quick Start

Run all experiments in sequence:
```bash
# Part 1: Test environment
python src/env.py

# Part 2: Train Monte-Carlo agent (creates reference Q-values)
python src/monte_carlo.py

# Part 3: Run Sarsa(λ) experiments
python src/sarsa_lambda.py

# Part 4: Run function approximation experiments
python src/function_approx.py
```

### Custom Experiments

**Train Monte-Carlo agent with custom parameters:**
```python
from src.monte_carlo import MonteCarloAgent

agent = MonteCarloAgent(N0=100)
agent.train(num_episodes=500000, verbose=True)
agent.save('my_agent.pkl')
```

**Test specific λ value with Sarsa(λ):**
```python
from src.sarsa_lambda import SarsaLambdaAgent

agent = SarsaLambdaAgent(lambd=0.5, N0=100)
agent.train(num_episodes=10000, verbose=True)
```

**Experiment with function approximation:**
```python
from src.function_approx import SarsaLambdaFA

agent = SarsaLambdaFA(lambd=0.4, alpha=0.01, epsilon=0.05)
agent.train(num_episodes=10000)
```

## Results

### Optimal Policy (Monte-Carlo)
The learned optimal policy shows intuitive behavior:
- **Hit** when player sum is low (≤ 16)
- **Stick** when player sum is high (≥ 17-20, depending on dealer card)
- More aggressive play against weak dealer cards (2-6)

### Sarsa(λ) Performance
- **Best λ**: Typically 0.4-0.6 (balances bias and variance)
- **λ=0 (Sarsa)**: Faster initial learning, may plateau higher
- **λ=1 (MC)**: Slower initial learning, competitive final performance

### Function Approximation
- **MSE**: Higher than tabular methods (approximation error)
- **Scalability**: Demonstrates principles for larger state spaces
- **Improvements**: Discussed in [docs/part5_discussion.md](docs/part5_discussion.md)

## Key Concepts Demonstrated

1. **Monte-Carlo Learning**: Learning from complete episodes
2. **Temporal Difference Learning**: Bootstrapping from current estimates
3. **Eligibility Traces**: Combining TD and MC (Sarsa(λ))
4. **Exploration vs Exploitation**: ε-greedy policy
5. **Function Approximation**: Generalization with linear features
6. **Coarse Coding**: Feature representation for continuous-like states

## Algorithm Comparison

| Method | Pros | Cons | Best Use Case |
|--------|------|------|---------------|
| **Monte-Carlo** | Unbiased, simple | High variance, slow | Episodic tasks, ground truth |
| **Sarsa (λ=0)** | Low variance, online | Biased initially | Fast learning needed |
| **Sarsa(λ) intermediate** | Balanced | Hyperparameter tuning | General purpose |
| **Function Approximation** | Scalable, compact | Approximation error | Large state spaces |

## References

- [David Silver's RL Course (UCL)](https://www.davidsilver.uk/teaching/)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- Easy21 Assignment Specification (included)

