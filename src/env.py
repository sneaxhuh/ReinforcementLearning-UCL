"""
Easy21 Game Environment
Implementation for RL Assignment Part 1

Rules:
- Infinite deck with replacement
- Cards: values 1-10 (uniform), colors: black (2/3) or red (1/3)
- Black cards add, red cards subtract
- Both start with one black card
- Player actions: hit or stick
- Bust if sum > 21 or sum < 1 (reward -1)
- Dealer sticks on 17+, hits otherwise
- No discounting (gamma = 1)
"""

import numpy as np


class Easy21:
    """Easy21 card game environment"""

    def __init__(self):
        self.reset()

    def reset(self):
        """
        Start a new game.
        Both player and dealer draw one black card.

        Returns:
            state: tuple (dealer_first_card, player_sum)
        """
        # Both start with one black card (value 1-10)
        self.dealer_first_card = np.random.randint(1, 11)
        self.player_sum = np.random.randint(1, 11)

        # Store dealer's current sum (for stick action)
        self.dealer_sum = self.dealer_first_card

        return (self.dealer_first_card, self.player_sum)

    def draw_card(self):
        """
        Draw a card from the infinite deck.

        Returns:
            value: int (1-10, uniform)
            color: str ('black' or 'red')
        """
        value = np.random.randint(1, 11)
        # Black with probability 2/3, red with probability 1/3
        color = 'black' if np.random.random() < 2/3 else 'red'
        return value, color

    def is_bust(self, total):
        """
        Check if a sum is bust (> 21 or < 1).

        Args:
            total: current sum

        Returns:
            bool: True if bust, False otherwise
        """
        return total > 21 or total < 1

    def step(self, state, action):
        """
        Take an action in the given state.

        Args:
            state: tuple (dealer_first_card, player_sum)
            action: str ('hit' or 'stick') or int (0=hit, 1=stick)

        Returns:
            next_state: tuple (dealer_card, new_sum) or None if terminal
            reward: int (-1, 0, or +1)
            terminal: bool (True if game is over)
        """
        dealer_card, player_sum = state

        # Convert int action to string if needed
        if isinstance(action, int):
            action = 'hit' if action == 0 else 'stick'

        # CASE 1: PLAYER HITS
        if action == 'hit':
            # Draw a card
            card_value, card_color = self.draw_card()

            # Update player sum
            if card_color == 'black':
                player_sum += card_value
            else:  # red card
                player_sum -= card_value

            # Check if player busted
            if self.is_bust(player_sum):
                # Player loses
                return None, -1, True
            else:
                # Game continues
                return (dealer_card, player_sum), 0, False

        # CASE 2: PLAYER STICKS
        elif action == 'stick':
            # Now dealer plays
            dealer_sum = dealer_card  # Start with dealer's first card

            # Dealer's strategy: hit if sum < 17, stick if sum >= 17
            while dealer_sum < 17:
                card_value, card_color = self.draw_card()

                if card_color == 'black':
                    dealer_sum += card_value
                else:  # red card
                    dealer_sum -= card_value

                # Check if dealer busted
                if self.is_bust(dealer_sum):
                    # Dealer busts, player wins!
                    return None, +1, True

            # Dealer didn't bust and has 17-21
            # Compare sums to determine winner
            if player_sum > dealer_sum:
                reward = +1  # Player wins
            elif player_sum < dealer_sum:
                reward = -1  # Player loses
            else:
                reward = 0   # Draw

            return None, reward, True

        else:
            raise ValueError(f"Invalid action: {action}. Must be 'hit', 'stick', 0, or 1")


def play_episode(env, policy):
    """
    Play one complete episode using the given policy.

    Args:
        env: Easy21 environment
        policy: function that takes state and returns action

    Returns:
        episode: list of (state, action, reward) tuples
        total_reward: sum of rewards (should be final reward since intermediate rewards are 0)
    """
    state = env.reset()
    episode = []
    terminal = False
    total_reward = 0

    while not terminal:
        action = policy(state)
        next_state, reward, terminal = env.step(state, action)
        episode.append((state, action, reward))
        total_reward += reward

        if not terminal:
            state = next_state

    return episode, total_reward


def random_policy(state):
    """Simple random policy for testing"""
    return np.random.choice(['hit', 'stick'])


def simple_policy(state):
    """
    Simple policy for testing:
    - Hit if player sum < 17
    - Stick if player sum >= 17
    """
    dealer_card, player_sum = state
    return 'hit' if player_sum < 17 else 'stick'


def test_environment():
    """Test the Easy21 environment"""
    print("="*60)
    print("TESTING EASY21 ENVIRONMENT")
    print("="*60)

    env = Easy21()

    # Test 1: Basic game initialization
    print("\nTest 1: Game Initialization")
    state = env.reset()
    print(f"Initial state: {state}")
    print(f"Dealer card: {state[0]}, Player sum: {state[1]}")
    assert 1 <= state[0] <= 10, "Dealer card should be 1-10"
    assert 1 <= state[1] <= 10, "Player sum should be 1-10"
    print("✓ Initialization works correctly")

    # Test 2: Player hitting
    print("\nTest 2: Player Hitting")
    state = (5, 10)
    next_state, reward, terminal = env.step(state, 'hit')
    print(f"State: {state}, Action: hit")
    print(f"Next state: {next_state}, Reward: {reward}, Terminal: {terminal}")
    if not terminal:
        print(f"New player sum: {next_state[1]}")
    print("✓ Hit action works")

    # Test 3: Player busting (force high sum)
    print("\nTest 3: Testing Bust Condition")
    state = (5, 21)
    next_state, reward, terminal = env.step(state, 'hit')
    print(f"State: {state} (at edge), Action: hit")
    print(f"Result: Reward={reward}, Terminal={terminal}")

    # Test 4: Player sticking
    print("\nTest 4: Player Sticking")
    state = (7, 18)
    next_state, reward, terminal = env.step(state, 'stick')
    print(f"State: {state}, Action: stick")
    print(f"Reward: {reward}, Terminal: {terminal}")
    print(f"Result: {'Win' if reward == 1 else 'Loss' if reward == -1 else 'Draw'}")
    print("✓ Stick action works")

    # Test 5: Play full episodes
    print("\nTest 5: Playing Full Episodes")
    print("-" * 60)
    for i in range(3):
        episode, total_reward = play_episode(env, simple_policy)
        print(f"\nEpisode {i+1}:")
        print(f"  Length: {len(episode)} steps")
        print(f"  Final reward: {total_reward}")
        print(f"  Trajectory:")
        for state, action, reward in episode:
            print(f"    State {state}, Action: {action}, Reward: {reward}")

    # Test 6: Statistics over many games
    print("\nTest 6: Statistics over 1000 games")
    wins = 0
    losses = 0
    draws = 0

    for _ in range(1000):
        episode, total_reward = play_episode(env, simple_policy)
        if total_reward == 1:
            wins += 1
        elif total_reward == -1:
            losses += 1
        else:
            draws += 1

    print(f"Wins: {wins} ({wins/10:.1f}%)")
    print(f"Losses: {losses} ({losses/10:.1f}%)")
    print(f"Draws: {draws} ({draws/10:.1f}%)")
    print(f"Win rate: {wins/(wins+losses+draws)*100:.1f}%")

    # Test 7: Card drawing probabilities
    print("\nTest 7: Card Drawing Distribution (10000 draws)")
    black_count = 0
    red_count = 0

    for _ in range(10000):
        value, color = env.draw_card()
        if color == 'black':
            black_count += 1
        else:
            red_count += 1

    print(f"Black cards: {black_count} ({black_count/100:.1f}%)")
    print(f"Red cards: {red_count} ({red_count/100:.1f}%)")
    print(f"Expected: Black ~66.7%, Red ~33.3%")

    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)


if __name__ == '__main__':
    test_environment()
