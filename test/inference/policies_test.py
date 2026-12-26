"""Tests of the policies"""

import numpy as np
import pytest

from agent_class import DQN_Agent
from game_class import Game2048_env
from inference.play import play_game
from inference.policies import agent_policy, random_policy
from model.factory import build_model
from utils.representations import build_representation

def test_random_policy_chooses_every_action():
    grid = np.zeros((4, 4), dtype=int)
    assert {random_policy(grid) for _ in range(200)} == {0, 1, 2, 3}

@pytest.mark.parametrize("kind", ["cnn", "large_cnn", "linear"])
def test_agent_policy_plays_in_eval_mode(params_path, kind):
    agent = DQN_Agent(params_path, build_model(params_path, kind))
    policy = agent_policy(agent, build_representation("one_hot", agent.n_channels))
    assert not agent.model.training
    result = play_game(Game2048_env(), policy, fallback=random_policy)
    assert set(result.actions) <= {0, 1, 2, 3}
