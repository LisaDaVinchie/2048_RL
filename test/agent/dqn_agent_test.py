"""Tests of the agent"""

from collections import deque

import numpy as np
import pytest
import torch as th
from torch import nn, optim

from agent.dqn_agent import DQNAgent, Experience

AGENT_PARAMS = {
    "grid_size": 4,
    "action_size": 4,
    "batch_size": 32,
    "gamma": 0.99,
    "epsilon": 0.1,
    "epsilon_decay": 0.995,
    "epsilon_min": 0.2,
    "target_update_freq": 1,
    "buffer_maxlen": 10000,
    "explore_for": 500,
    "epsilon_decay_kind": "multiply",
    "steps_ahead": 2,
    "tau": 1
}

class DummyModel(nn.Module):
    """Single layer model"""

    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(16, 4)

    def forward(self, x):
        """Return the Q values of a batch of grids"""
        return self.fc(x.view(-1, 16))

needs_gpu = pytest.mark.skipif(not th.cuda.is_available(), reason="there is no GPU")

@pytest.fixture(name="agent", params=["cpu", pytest.param("cuda", marks=needs_gpu)])
def fixture_agent(write_params, request):
    """Agent with a dummy model, on each available device"""
    model = DummyModel()
    return DQNAgent(
        params_path=write_params({"agent": AGENT_PARAMS}),
        model=model,
        loss_function=nn.MSELoss(),
        optimizer=optim.Adam(model.parameters()),
        device=request.param
    )

def fill_buffer(agent, n_experiences, done=False, reward=None):
    """Store random experiences"""
    for _ in range(n_experiences):
        state, next_state = np.random.randn(2, 1, 4, 4)
        action = np.random.randint(0, agent.action_size)
        agent.store_to_buffer(Experience(
            state, action, np.random.rand() if reward is None else reward, next_state, done,
            next_valid_actions=np.ones(agent.action_size, dtype=bool)
        ))

def test_agent_initialization(agent):
    assert isinstance(agent.model, nn.Module)
    assert isinstance(agent.replay_buffer, deque)
    assert agent.state_size == 16
    for name, value in AGENT_PARAMS.items():
        assert getattr(agent, name) == value

def test_unknown_epsilon_decay_is_rejected(params_path):
    with pytest.raises(ValueError):
        DQNAgent(params_path, DummyModel(), epsilon_decay_kind="unknown")

def test_choose_action(agent):
    action, _ = agent.choose_action(np.random.rand(1, 1, 4, 4))
    assert action in range(agent.action_size)

def test_store_to_buffer(agent):
    fill_buffer(agent, 1)
    assert len(agent.replay_buffer) == 1

def test_train_step(agent):
    fill_buffer(agent, 2 * agent.batch_size)
    initial_weights = agent.model.fc.weight.clone()
    agent.train_step(episode=2)
    assert not th.equal(initial_weights, agent.model.fc.weight)
    assert np.isfinite(agent.loss.item())
    assert not th.isnan(agent.current_state_values).any()

def test_train_step_without_enough_samples(agent):
    fill_buffer(agent, agent.batch_size - 1)
    agent.train_step(episode=2)
    assert agent.loss is None

@pytest.mark.parametrize("done, target", [(True, 3.0), (False, 3.0 + 0.99 * 7.0)])
def test_no_future_reward_after_a_terminal_state(agent, done, target):
    with th.no_grad():
        agent.target_model.fc.weight.zero_()
        agent.target_model.fc.bias.fill_(7.0)
    fill_buffer(agent, 5, done=done, reward=3.0)
    _, targets = agent._compute_q_values(list(agent.replay_buffer))  # pylint: disable=protected-access
    assert targets.tolist() == pytest.approx([target] * 5)

def test_update_target_model(agent):
    fill_buffer(agent, agent.batch_size)
    agent.train_step(episode=agent.target_update_freq)
    assert th.equal(agent.model.fc.weight, agent.target_model.fc.weight)

def test_save_and_load(agent, tmp_path):
    saved_weights = agent.model.fc.weight.clone()
    agent.save(tmp_path / "model.pth")
    with th.no_grad():
        agent.model.fc.weight.fill_(0.0)

    agent.load(tmp_path / "model.pth")
    assert th.equal(agent.model.fc.weight, saved_weights)
    assert th.equal(agent.target_model.fc.weight, saved_weights)

def test_models_are_on_the_device_of_the_agent(agent):
    for model in (agent.model, agent.target_model):
        assert model.fc.weight.device.type == agent.device.type

def test_device_is_the_cpu_by_default(params_path):
    assert DQNAgent(params_path, DummyModel()).device == th.device("cpu")

@needs_gpu
@pytest.mark.parametrize("source, destination", [("cuda", "cpu"), ("cpu", "cuda")])
def test_weights_can_be_loaded_on_another_device(params_path, tmp_path, source, destination):
    trained = DQNAgent(params_path, DummyModel(), device=source)
    trained.save(tmp_path / "model.pth")
    loaded = DQNAgent(params_path, DummyModel(), device=destination)
    loaded.load(tmp_path / "model.pth")
    assert loaded.model.fc.weight.device.type == destination
    assert th.equal(loaded.model.fc.weight.cpu(), trained.model.fc.weight.cpu())

@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_only_valid_actions_are_chosen(agent, epsilon):
    agent.epsilon = epsilon
    with th.no_grad():
        agent.model.fc.weight.zero_()
        agent.model.fc.bias.copy_(th.tensor([9.0, 1.0, 2.0, 8.0]))
    valid_actions = np.array([False, True, True, False])
    chosen = {
        int(agent.choose_action(np.zeros((1, 4, 4)), valid_actions=valid_actions)[0])
        for _ in range(100)
    }
    assert chosen == ({2} if epsilon == 0.0 else {1, 2})

@pytest.mark.parametrize("done, valid_actions, target", [
    (False, [False, True, True, False], 3.0 + 0.99 * 2.0),
    (True, [False] * 4, 3.0),
])
def test_target_ignores_the_actions_that_cannot_be_chosen(agent, done, valid_actions, target):
    with th.no_grad():
        agent.target_model.fc.weight.zero_()
        agent.target_model.fc.bias.copy_(th.tensor([9.0, 1.0, 2.0, 8.0]))
    state = np.zeros((1, 4, 4))
    agent.store_to_buffer(Experience(state, 0, 3.0, state, done, np.array(valid_actions)))
    _, targets = agent._compute_q_values(list(agent.replay_buffer))  # pylint: disable=protected-access
    assert targets.tolist() == pytest.approx([target])
