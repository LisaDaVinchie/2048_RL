"""Tests of the games played without training"""

import numpy as np
import pytest

from agent_class import DQN_Agent
from game_class import Game2048_env
from inference.play import agent_policy, play_game, play_games, random_policy
from model.factory import build_model
from utils.representations import build_representation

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

def test_play_game_counts_moves():
    actions = iter([0, 0, 1])
    result = play_game(ScriptedEnv(), lambda grid: next(actions))
    assert (result.score, result.max_value) == (8, 8)
    assert (result.useless_moves, result.valid_moves) == (2, 1)
    assert result.actions == [0, 0, 1]

def test_fallback_replaces_useless_move():
    result = play_game(ScriptedEnv(), lambda grid: 0, fallback=lambda grid: 1)
    assert (result.useless_moves, result.valid_moves) == (1, 0)
    assert (result.score, result.actions) == (8, [1])

def test_random_games_finish():
    results = play_games(3, Game2048_env(), random_policy)
    assert len(results) == 3
    assert all(result.max_value >= 4 and result.valid_moves > 0 for result in results)

@pytest.mark.parametrize("kind", ["cnn", "large_cnn", "linear"])
def test_agent_policy_plays_in_eval_mode(params_path, kind):
    agent = DQN_Agent(params_path, build_model(params_path, kind))
    policy = agent_policy(agent, build_representation("one_hot", agent.n_channels))
    assert not agent.model.training
    result = play_game(Game2048_env(), policy, fallback=random_policy)
    assert set(result.actions) <= {0, 1, 2, 3}
