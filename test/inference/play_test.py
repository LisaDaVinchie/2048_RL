"""Tests of the games played without training"""

import numpy as np

from game_class import Game2048_env
from inference.play import play_game, play_games
from inference.policies.base import BasePolicy
from inference.policies.random import RandomPolicy

class ScriptedEnv:  # pylint: disable=too-few-public-methods
    """Environment where action 0 changes nothing and action 1 ends the game"""

    def reset(self):
        """Return the initial grid"""
        return np.array([[2, 0], [0, 0]])

    def step(self, grid, action):
        """Return the grid, whether the game is over and the reward"""
        if action == 0:
            return grid.copy(), False, 0
        return np.array([[8, 4], [2, 4]]), True, 8

class ScriptedPolicy(BasePolicy):  # pylint: disable=too-few-public-methods
    """Policy playing the given actions in order"""

    def __init__(self, *actions):
        self.actions = iter(actions)

    def choose_action(self, grid):
        return next(self.actions)

def test_play_game_counts_moves():
    result = play_game(ScriptedEnv(), ScriptedPolicy(0, 0, 1))
    assert (result.score, result.max_value) == (8, 8)
    assert (result.useless_moves, result.valid_moves) == (2, 1)
    assert result.actions == [0, 0, 1]

def test_fallback_replaces_useless_move():
    result = play_game(ScriptedEnv(), ScriptedPolicy(0), fallback=ScriptedPolicy(1))
    assert (result.useless_moves, result.valid_moves) == (1, 0)
    assert (result.score, result.actions) == (8, [1])

def test_random_games_finish():
    results = play_games(3, Game2048_env(), RandomPolicy())
    assert len(results) == 3
    assert all(result.max_value >= 4 and result.valid_moves > 0 for result in results)
