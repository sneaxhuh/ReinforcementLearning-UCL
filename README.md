# Easy21 - Reinforcement Learning Assignment

Implementation of the Easy21 card game and reinforcement learning algorithms from David Silver's UCL RL course.

## Project Structure

```
ReinforcementLearning-UCL/
├── src/
│   ├── env.py                    # Easy21 game environment
│   ├── monte_carlo.py            # Monte-Carlo Control (Part 2)
│   ├── sarsa_lambda.py           # Sarsa(λ) with eligibility traces (Part 3)
│   └── function_approx.py        # Linear function approximation (Part 4)
├── results/                      # Generated plots and saved models
└── README.md
```

## Implementations

### Part 1: Easy21 Environment ✓

Game environment implementation with correct state transitions and reward structure.

### Part 2: Monte-Carlo Control ✓

Tabular Monte-Carlo control with ε-greedy exploration (500k episodes).

### Part 3: Sarsa(λ) with Eligibility Traces ✓

TD learning with eligibility traces. Tested λ ∈ {0, 0.1, ..., 1.0}. Results show intermediate λ values (0.4-0.6) perform best.

### Part 4: Linear Function Approximation ✓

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
cd src
python function_approx.py
```

**Outputs:**
- MSE vs λ plot with function approximation
- Comparison with tabular methods

**Key Insights:**
- Function approximation achieves higher MSE than tabular (expected)
- Easy21's small state space (210 states) doesn't require generalization
- Demonstrates scaling principles for larger problems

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
cd src

# Run all parts in sequence
python env.py              # Part 1
python monte_carlo.py      # Part 2
python sarsa_lambda.py     # Part 3  
python function_approx.py  # Part 4
```

## Algorithm Comparison

| Method | Pros | Cons |
|--------|------|------|
| **Monte-Carlo** | Unbiased, simple | High variance, slow |
| **Sarsa (λ=0)** | Low variance, online | Biased initially |
| **Sarsa(λ) intermediate** | Balanced | Hyperparameter tuning |
| **Function Approximation** | Scalable, compact | Approximation error |

## Key Concepts

1. **Monte-Carlo Learning**: Learning from complete episodes
2. **Temporal Difference Learning**: Bootstrapping from current estimates
3. **Eligibility Traces**: Combining TD and MC (Sarsa(λ))
4. **Function Approximation**: Generalization with linear features
5. **Coarse Coding**: Feature representation for continuous-like states

## References

- [David Silver's RL Course (UCL)](https://www.davidsilver.uk/teaching/)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)

## License

MIT License
