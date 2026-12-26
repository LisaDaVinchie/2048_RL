"""Play games with a policy, without training"""

from dataclasses import dataclass, field
from typing import Callable, List

import numpy as np

from agent_class import DQN_Agent
from game_class import Game2048_env

# Choose an action from the grid
Policy = Callable[[np.ndarray], int]

@dataclass
class GameResult:
    """Outcome of a game"""

    score: int = 0
    max_value: int = 0
    useless_moves: int = 0
    valid_moves: int = 0
    actions: List[int] = field(default_factory=list)

def random_policy(grid: np.ndarray) -> int:  # pylint: disable=unused-argument
    """Choose any of the four actions"""
    return np.random.randint(0, 4)

def agent_policy(
        agent: DQN_Agent, encode_function: Callable[[np.ndarray], np.ndarray]
    ) -> Policy:
    """Choose the action with the highest Q value"""
    # Without this, batch normalization and dropout would behave as during the training
    agent.model.eval()

    return lambda grid: int(agent.choose_action(encode_function(grid), training=False)[0])

def play_game(game_env: Game2048_env, policy: Policy, fallback: Policy = None) -> GameResult:
    """Play until the game is over.

    A deterministic policy that chooses a move leaving the grid unchanged would
    repeat it forever: pass a `fallback` to choose another move in that case.
    """
    result = GameResult()
    grid = game_env.reset()
    done = False

    while not done:
        action = policy(grid)
        next_grid, done, reward = game_env.step(grid, action)

        if not done and np.array_equal(grid, next_grid):
            result.useless_moves += 1
            if fallback is not None:
                action = fallback(grid)
                next_grid, done, reward = game_env.step(grid, action)
        else:
            result.valid_moves += 1

        result.score += reward
        result.actions.append(action)
        result.max_value = max(result.max_value, int(np.max(next_grid)))
        grid = next_grid

    return result

def play_games(
        n_games: int, game_env: Game2048_env, policy: Policy, fallback: Policy = None
    ) -> List[GameResult]:
    """Play the given number of games"""
    return [play_game(game_env, policy, fallback) for _ in range(n_games)]
