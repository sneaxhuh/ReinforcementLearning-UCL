# Easy21 - Reinforcement Learning Assignment

Implementation of the Easy21 card game and reinforcement learning algorithms from David Silver's UCL RL course.

## Overview

This project implements solutions to the Easy21 assignment. Easy21 is a simplified Blackjack-like card game designed to demonstrate fundamental RL concepts.

## Project Structure

```
ReinforcementLearning-UCL/
├── src/
│   ├── env.py                    # Easy21 game environment
│   └── monte_carlo.py            # Monte-Carlo Control (Part 2)
├── results/
│   ├── value_function_mc.png     # Optimal value function
│   ├── policy_mc.png             # Optimal policy
│   └── monte_carlo_agent.pkl     # Saved Q-values
├── requirements.txt
└── README.md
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

### Part 1: Easy21 Environment ✓

Implementation of the game environment with proper state transitions and reward structure.

**Run environment demo:**
```bash
cd src
python env.py
```

### Part 2: Monte-Carlo Control ✓

Tabular Monte-Carlo control using ε-greedy exploration.

**Algorithm:**
- First-visit Monte-Carlo updates
- Learning rate: α = 1/N(s,a)
- Exploration rate: ε = N₀/(N₀ + N(s)) where N₀ = 100
- Training episodes: 500,000

**Run:**
```bash
cd src
python monte_carlo.py
```

**Outputs:**
- Optimal value function V*(s) as 3D surface plot
- Optimal policy π*(s) as 2D heatmap  
- Saved Q-values for use in later parts

**Results:**
The learned optimal policy shows intuitive behavior:
- **Hit** when player sum is low (≤ 16)
- **Stick** when player sum is high (≥ 17-20, depending on dealer card)
- More aggressive play against weak dealer cards (2-6)

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/ReinforcementLearning-UCL.git
cd ReinforcementLearning-UCL

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```python
from src.monte_carlo import MonteCarloAgent

# Create and train agent
agent = MonteCarloAgent(N0=100)
agent.train(num_episodes=500000)

# Get learned policy
policy = agent.get_policy()
```

## References

- [David Silver's RL Course (UCL)](https://www.davidsilver.uk/teaching/)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)

## License

MIT License
