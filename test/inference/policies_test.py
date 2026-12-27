"""Tests of the policies"""

import numpy as np
import pytest
import torch as th

from agent.dqn_agent import DQNAgent
from game.env import Game2048Env
from inference.play import play_game
from inference.policies.agent import AgentPolicy
from inference.policies.base import BasePolicy
from inference.policies.factory import build_policy
from inference.policies.random import RandomPolicy
from model.factory import build_model
from utils.representations import build_representation

def test_random_policy_chooses_every_action():
    policy = RandomPolicy()
    grid = np.zeros((4, 4), dtype=int)
    assert {policy.choose_action(grid) for _ in range(200)} == {0, 1, 2, 3}

@pytest.mark.parametrize("kind", ["cnn", "large_cnn", "linear"])
def test_agent_policy_plays_in_eval_mode(params_path, kind):
    agent = DQNAgent(params_path, build_model(params_path, kind))
    env = Game2048Env()
    policy = AgentPolicy(
        agent, build_representation("one_hot", agent.n_channels), env.valid_actions
    )
    assert not agent.model.training
    result = play_game(env, policy)
    assert set(result.actions) <= {0, 1, 2, 3}
    assert result.useless_moves == 0

def test_base_policy_is_abstract():
    with pytest.raises(TypeError):
        BasePolicy()  # pylint: disable=abstract-class-instantiated

def test_factory_builds_random_policy():
    assert isinstance(build_policy("random"), RandomPolicy)

def test_factory_builds_agent_with_its_weights(params_path, tmp_path):
    weights_path = tmp_path / "weights.pth"
    weights = build_model(params_path, "cnn").state_dict()
    th.save(weights, weights_path)

    policy = build_policy("agent", params_path=params_path, weights_path=weights_path)

    assert isinstance(policy, AgentPolicy)
    loaded = policy.agent.model.state_dict()
    assert all(th.equal(loaded[name], value) for name, value in weights.items())

def test_factory_rejects_unknown_kind():
    with pytest.raises(ValueError, match="Invalid policy kind"):
        build_policy("unknown")

def test_factory_requires_the_weights_of_the_agent(params_path):
    with pytest.raises(TypeError, match="weights_path"):
        build_policy("agent", params_path=params_path)
