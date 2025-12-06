# Easy21 - Reinforcement Learning Assignment

Implementation of the Easy21 card game and reinforcement learning algorithms from David Silver's UCL RL course.

## Project Structure

```
ReinforcementLearning-UCL/
├── src/
│   ├── env.py                    # Easy21 game environment
│   ├── monte_carlo.py            # Monte-Carlo Control (Part 2)
│   └── sarsa_lambda.py           # Sarsa(λ) with eligibility traces (Part 3)
├── results/
│   ├── value_function_mc.png
│   ├── policy_mc.png
│   ├── mse_vs_lambda.png         # MSE comparison for different λ
│   ├── learning_curves.png       # Learning curves for λ=0 and λ=1
│   └── *.pkl                     # Saved models and results
└── README.md
```

## Implementations

### Part 1: Easy21 Environment ✓

Game environment with proper state transitions and reward structure.

### Part 2: Monte-Carlo Control ✓

Tabular Monte-Carlo control with ε-greedy exploration. Trained for 500k episodes to learn optimal policy.

### Part 3: Sarsa(λ) with Eligibility Traces ✓

Temporal difference learning with eligibility traces, comparing different λ values.

**Algorithm:**
- Sarsa(λ) with accumulating eligibility traces
- Same exploration/learning schedules as Part 2
- Lambda values tested: {0.0, 0.1, 0.2, ..., 1.0}
- 10 independent runs, 1000 episodes each

**Run:**
```bash
cd src
python sarsa_lambda.py
```

**Outputs:**
- MSE vs λ plot (comparison against Monte-Carlo Q-values)
- Learning curves for λ=0 (pure TD) and λ=1 (pure MC)

**Key Insights:**
- λ=0: Sarsa (one-step TD, low variance, some bias)
- λ=1: Monte-Carlo (high variance, unbiased)
- Intermediate λ: Best trade-off, typically λ ∈ [0.3, 0.6]

## Installation

```bash
git clone https://github.com/yourusername/ReinforcementLearning-UCL.git
cd ReinforcementLearning-UCL
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

```bash
# Run all parts in sequence
cd src

# Part 1: Test environment
python env.py

# Part 2: Train Monte-Carlo agent
python monte_carlo.py

# Part 3: Run Sarsa(λ) experiments  
python sarsa_lambda.py
```

## Key Concepts

- **Monte-Carlo Learning**: Learning from complete episodes
- **Temporal Difference Learning**: Bootstrapping from current estimates
- **Eligibility Traces**: Combining TD and MC (Sarsa(λ))
- **ε-greedy Exploration**: Balance between exploration and exploitation

## References

- [David Silver's RL Course (UCL)](https://www.davidsilver.uk/teaching/)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)

## License

MIT License
