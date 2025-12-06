# Easy21 - Reinforcement Learning Assignment

Implementation of the Easy21 card game and reinforcement learning algorithms from David Silver's UCL RL course.

## Project Structure

```
ReinforcementLearning-UCL/
├── src/
│   └── env.py                    # Easy21 game environment (Part 1)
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

## Part 1: Easy21 Environment ✓

Implementation of the game environment with proper state transitions and reward structure.

**Key Features:**
- State representation: `(dealer_showing, player_sum)`
- Actions: `'hit'` or `'stick'`
- Efficient card drawing with correct probability distributions
- Complete dealer simulation when player sticks

**Run environment demo:**
```bash
cd src
python env.py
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

```python
from src.env import Easy21, play_episode, simple_policy

# Create environment
env = Easy21()

# Play one episode with simple policy
episode, total_reward = play_episode(env, simple_policy)

print(f"Episode length: {len(episode)}")
print(f"Final reward: {total_reward}")
```

## References

- [David Silver's RL Course (UCL)](https://www.davidsilver.uk/teaching/)
- [Sutton & Barto - Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book-2nd.html)
- Easy21 Assignment Specification

## License

MIT License - See LICENSE file for details
