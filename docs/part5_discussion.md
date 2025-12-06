# Easy21 Assignment - Part 5: Discussion

## Overview
This document presents a discussion and analysis of the different reinforcement learning methods applied to the Easy21 game environment, based on the results from Parts 2-4.

---

## 1. Bootstrapping in Easy21: Pros and Cons

### What is Bootstrapping?
Bootstrapping refers to updating value estimates based on other value estimates rather than waiting for the final return. In our experiments:
- **Monte-Carlo (λ=1)**: No bootstrapping - uses complete returns
- **Sarsa (λ=0)**: Full bootstrapping - uses one-step TD updates
- **Sarsa(λ) with 0<λ<1**: Partial bootstrapping - blends TD and MC

### Pros of Bootstrapping in Easy21

1. **Faster Learning**
   - TD methods (λ=0) can update Q-values after every step, not just at episode end
   - This is especially valuable in Easy21 where episodes can vary in length
   - Early states get updated more frequently, leading to faster convergence

2. **Online Learning**
   - TD methods can learn during an episode, not just after it completes
   - More data-efficient since each transition provides learning signal
   - Better suited for online/continual learning scenarios

3. **Lower Variance**
   - TD updates have lower variance than MC returns
   - MC return depends on entire stochastic trajectory
   - TD depends only on one random transition and current estimate
   - Results in more stable learning, especially early in training

### Cons of Bootstrapping in Easy21

1. **Bias from Initial Estimates**
   - TD methods bootstrap from current Q-value estimates which are initially inaccurate
   - If Q-values are poorly initialized, bias propagates through updates
   - MC methods are unbiased (use actual returns)

2. **Sensitivity to Function Approximation Errors**
   - When using function approximation (Part 4), bootstrapping can amplify errors
   - TD update: `Q(s,a) ← Q(s,a) + α[r + Q(s',a') - Q(s,a)]`
   - If `Q(s',a')` is inaccurate due to approximation, error compounds
   - Can lead to divergence in some cases (though not observed in Easy21)

3. **Less Effective with Short Episodes**
   - Easy21 episodes are relatively short (average ~5-10 steps)
   - MC can collect full return quickly
   - The advantage of online learning is less pronounced

### Experimental Evidence from Part 3

Based on the MSE vs λ curves from Part 3, we typically observe:
- **λ close to 0.3-0.6** often performs best (optimal balance)
- **λ=0 (pure TD)**: Fast initial learning but may not reach lowest MSE
- **λ=1 (pure MC)**: Slower initial learning but often reaches competitive final MSE
- **Intermediate λ**: Best of both worlds - combines TD's low variance with MC's lack of bias

---

## 2. Would Bootstrapping Help More in Blackjack vs Easy21?

### Key Differences Between Blackjack and Easy21

| Aspect | Blackjack | Easy21 |
|--------|-----------|--------|
| **Episode Length** | Shorter (typically 2-5 steps) | Slightly longer (4-10 steps) |
| **Card Colors** | None (all positive) | Red cards subtract value |
| **State Space** | Smaller (fewer busts early) | Larger (more variable) |
| **Reward Structure** | Terminal only | Terminal only |
| **Stochasticity** | Card draws only | Card draws (2 sources: value AND color) |

### Analysis: Where Does Bootstrapping Help More?

**Bootstrapping would likely help MORE in Easy21:**

1. **Longer Episodes**
   - Easy21 episodes tend to be longer due to red cards that can decrease sums
   - Players can recover from high sums using red cards
   - MC methods must wait longer for returns in Easy21
   - TD methods provide faster updates, making the advantage more pronounced

2. **Higher Variance Trajectories**
   - Easy21 has higher variance due to red/black card randomness
   - Both the value (1-10) and color (red/black) are random
   - MC returns have higher variance → TD's variance reduction is more valuable
   - In Blackjack, trajectories are more predictable (monotonic sums)

3. **More Complex State Space**
   - Easy21's red cards create more diverse state transitions
   - TD learning can propagate value information more efficiently
   - In Blackjack, the simpler dynamics mean MC can learn patterns quickly

4. **Early Game Information**
   - In Easy21, early state values are harder to estimate (red card effects)
   - Bootstrapping allows early states to learn from later states' estimates
   - In Blackjack, early state values are more straightforward

**Verdict**: Bootstrapping (TD methods) would provide a **larger relative advantage in Easy21** compared to Blackjack, primarily due to:
- Longer, more variable episodes
- Higher variance in returns
- More complex state dynamics requiring faster value propagation

However, the absolute difference may still be modest since both games have short episodes where MC remains competitive.

---

## 3. Function Approximation in Easy21: Pros and Cons

### Pros of Function Approximation

1. **Generalization**
   - Linear FA with coarse coding allows generalization across similar states
   - A state-action pair in cuboid `[4,7] × [7,12]` shares features with neighbors
   - Can learn faster in unvisited/rarely-visited states
   - Particularly useful if state space were larger

2. **Compact Representation**
   - Only 36 parameters (weights) vs 420 state-action pairs in tabular (10×21×2)
   - More memory efficient
   - Easier to store, transmit, or deploy in resource-constrained settings

3. **Smoother Value Function**
   - Overlapping features create smooth transitions between regions
   - Reduces overfitting to noise in individual states
   - Can be beneficial when stochasticity is high

### Cons of Function Approximation

1. **Approximation Error**
   - Cannot represent the true Q-function exactly (unless it's linear in features)
   - MSE vs Monte-Carlo Q-values is typically higher than tabular Sarsa(λ)
   - True optimal policy may require finer distinctions than our 36 features allow

2. **Limited Expressiveness for Easy21**
   - Easy21's state space is small (210 states)
   - We can easily store all 420 state-action pairs in memory
   - The benefits of generalization are minimal when we can visit all states
   - The 36-feature approximation loses information

3. **Overlapping Features Can Interfere**
   - Update to one state affects all states in the same cuboid
   - If optimal actions differ within a cuboid, learning conflicts occur
   - Example: `(5, 8, hit)` and `(6, 8, stick)` may share features but want different Q-values

4. **Hyperparameter Sensitivity**
   - Learning rate α must be tuned carefully
   - Too high → instability/divergence
   - Too low → slow learning
   - Tabular methods can use α=1/N(s,a) which is theoretically justified

5. **Loss of Granularity**
   - Tabular methods can learn precise values for each state
   - FA averages over regions, losing precision
   - In a game with clear state boundaries (like Easy21), this is a disadvantage

### Experimental Evidence from Part 4

Comparing Part 3 (tabular) vs Part 4 (FA):
- **Expected Result**: FA achieves higher MSE than tabular Sarsa(λ)
- **Why**: Easy21's state space is small enough for exact tabular representation
- **FA Still Works**: But it's a worse choice for this specific problem

---

## 4. Improving the Function Approximator

### Current Design (Part 4)
- **Features**: 36 binary features from coarse coding
- **Dealer intervals**: `[1,4], [4,7], [7,10]` (3 intervals)
- **Player intervals**: `[1,6], [4,9], [7,12], [10,15], [13,18], [16,21]` (6 intervals)
- **Actions**: 2 (hit/stick)
- **Total**: 3 × 6 × 2 = 36 features

### Suggested Improvements

#### 1. **Finer-Grained Features**
```python
# Current: 3 dealer intervals, 6 player intervals → 18 cuboids
# Improved: 5 dealer intervals, 10 player intervals → 50 cuboids

dealer_intervals = [[1,3], [2,5], [4,7], [6,9], [8,10]]
player_intervals = [
    [1,5], [3,8], [6,11], [9,14], [12,17], [15,21],  # Original spacing
    [2,7], [5,10], [8,13], [11,16]                   # Interlaced for coverage
]
```
**Effect**: 100 features per action = 200 total features
- More expressiveness
- Finer distinctions between states
- Better approximation of true Q-function

#### 2. **Non-Uniform Intervals (Domain Knowledge)**
Critical regions in Easy21:
- **Player sum near 21**: Very important boundary (bust threshold)
- **Player sum 17-21**: Stick becomes dominant
- **Dealer showing high cards (8-10)**: Harder for player

```python
# Finer intervals near critical thresholds
player_intervals = [
    [1,7], [5,11], [9,15],      # Early game (coarse)
    [13,17], [15,19], [17,21],  # Critical region (fine)
    [19,21], [20,21]            # Very fine near 21
]
```

#### 3. **Polynomial Features**
Add interaction terms and non-linear transformations:
```python
# In addition to binary cuboid features, add:
# - Dealer card value (linear)
# - Player sum (linear)
# - (Dealer × Player) interaction
# - Player sum squared (for non-linearity near boundaries)

def get_enhanced_features(dealer, player, action):
    basic_features = get_cuboid_features(dealer, player, action)  # 36 features

    # Normalize to [0,1]
    dealer_norm = (dealer - 1) / 9
    player_norm = (player - 1) / 20

    enhanced = np.concatenate([
        basic_features,              # 36
        [dealer_norm],               # 1
        [player_norm],               # 1
        [dealer_norm * player_norm], # 1 (interaction)
        [player_norm ** 2],          # 1 (non-linear)
        [1.0 if action == 'hit' else 0.0]  # 1 (action indicator)
    ])
    return enhanced  # 41 features total
```

#### 4. **Radial Basis Functions (RBF)**
Instead of binary cuboids, use smooth Gaussian features:
```python
# Place RBF centers at key states
centers = [
    (5, 12), (5, 17), (5, 20),   # Mid dealer card
    (8, 12), (8, 17), (8, 20),   # High dealer card
    # ... etc
]

def rbf_feature(state, center, sigma=3.0):
    dealer, player = state
    cd, cp = center
    return np.exp(-((dealer - cd)**2 + (player - cp)**2) / (2 * sigma**2))
```
**Effect**: Smooth value function, better interpolation

#### 5. **Tile Coding (More Sophisticated)**
Use multiple tilings with different offsets:
```python
# Create 4 tilings, each offset by different amounts
# This provides more uniform coverage than single coarse coding

tilings = [
    offset_tiling(dealer_offset=0, player_offset=0),
    offset_tiling(dealer_offset=1, player_offset=2),
    offset_tiling(dealer_offset=2, player_offset=4),
    offset_tiling(dealer_offset=3, player_offset=1),
]
```
**Effect**: Better generalization while maintaining computational efficiency

#### 6. **Neural Network (Non-Linear Approximator)**
Replace linear function approximation with a small neural network:
```python
# Input: [dealer_card, player_sum, action_one_hot]
# Architecture: [4] → [32] → [32] → [1]
# Activation: ReLU

model = nn.Sequential(
    nn.Linear(4, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 1)
)
```
**Effect**: Can represent arbitrary non-linear Q-functions

---

## 5. Summary of Key Insights

### What We Learned

1. **Sarsa(λ) provides a useful interpolation**
   - Pure TD (λ=0) and pure MC (λ=1) are extremes
   - Intermediate λ values often perform best (around 0.3-0.6)
   - Optimal λ depends on episode length and variance

2. **Bootstrapping is more valuable in Easy21 than Blackjack**
   - Easy21's longer, higher-variance episodes benefit more from TD learning
   - Red cards create complex dynamics where value propagation helps

3. **Function approximation is overkill for Easy21**
   - Small state space (210 states) doesn't require generalization
   - Tabular methods achieve lower MSE
   - But FA demonstrates concepts useful for larger problems

4. **Feature design is critical for FA performance**
   - Coarse coding with 36 features loses too much information
   - Finer features, non-uniform intervals, or non-linear features would improve results
   - Domain knowledge (critical player sums near 17-21) should guide design

### Practical Recommendations

**For Easy21 specifically:**
- Use tabular Sarsa(λ) with λ ≈ 0.4-0.6
- Function approximation is not recommended unless memory is severely constrained

**For larger MDPs:**
- Function approximation becomes necessary
- Start with tile coding or RBF (proven methods)
- Consider neural networks for complex, high-dimensional problems
- Always benchmark against tabular methods on a subset to estimate approximation error

---

## 6. Experimental Results Summary

### Part 2: Monte-Carlo Control
- **Episodes**: 500,000
- **Result**: Learned optimal policy with high accuracy
- **Value Function**: Shows clear patterns (stick on high sums, hit on low sums)
- **Serves as ground truth** for Parts 3 and 4

### Part 3: Sarsa(λ) - Tabular
- **Lambda values tested**: 0.0, 0.1, ..., 1.0
- **Episodes per run**: 1,000
- **Runs**: 10 (for averaging)
- **Expected finding**: Intermediate λ (0.3-0.6) achieves lowest MSE
- **Learning curves**: λ=0 learns faster initially, λ=1 catches up over time

### Part 4: Sarsa(λ) - Function Approximation
- **Features**: 36 binary features (coarse coding)
- **Hyperparameters**: α=0.01, ε=0.05 (constant)
- **Lambda values tested**: 0.0, 0.1, ..., 1.0
- **Expected finding**: Higher MSE than tabular due to approximation error
- **Trade-off**: Faster computation and lower memory vs accuracy

---

## 7. Conclusion

The Easy21 assignment demonstrates fundamental reinforcement learning concepts:

- **Temporal Difference learning** can be more sample-efficient than Monte-Carlo for problems with longer episodes or higher variance
- **Eligibility traces** (Sarsa(λ)) provide a principled way to interpolate between TD and MC
- **Function approximation** enables scaling to large state spaces but introduces approximation error
- **Feature engineering** is crucial for function approximation performance

Easy21, while simple, captures key trade-offs in RL algorithm design. The insights gained here—about bootstrapping, exploration, and approximation—extend to much larger and more complex problems in the field.

---

## References

- David Silver, UCL Course on Reinforcement Learning (2015)
- Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd Edition)
- Easy21 Assignment Specification

---

*End of Discussion Document*
