"""Tests of the training loop"""

import numpy as np
import pytest

from training.train_agent import build_trainer

@pytest.fixture(name="trainer")
def fixture_trainer(params_path):
    """Trainer of a small model"""
    return build_trainer(params_path)

def test_episode_fills_the_replay_buffer(trainer):
    stats = trainer.play_episode()
    assert len(trainer.agent.replay_buffer) == stats.useless_moves + stats.valid_moves
    experience = trainer.agent.replay_buffer[0]
    assert experience.state.shape == experience.next_state.shape == (12, 4, 4)
    assert experience.action in range(4)
    assert not experience.done
    assert experience.next_valid_actions.any()

def test_only_the_last_move_is_terminal(trainer):
    trainer.play_episode()
    dones = [experience.done for experience in trainer.agent.replay_buffer]
    assert dones == [False] * (len(dones) - 1) + [True]
    assert not trainer.agent.replay_buffer[-1].next_valid_actions.any()

@pytest.mark.parametrize("epsilon", [0.0, 1.0])
def test_every_move_changes_the_grid(trainer, epsilon):
    trainer.agent.epsilon = epsilon
    stats = trainer.play_episode()
    assert stats.useless_moves == 0
    assert not any(np.array_equal(e.state, e.next_state) for e in trainer.agent.replay_buffer)

def test_train_records_every_episode(trainer):
    history = trainer.train(3)
    assert all(len(values) == 3 for values in vars(history).values())
    assert history.epsilon == pytest.approx([0.81, 0.729, 0.6561])
    assert np.isfinite(history.loss).all()

def test_loss_is_nan_until_the_buffer_holds_a_batch(trainer):
    trainer.agent.batch_size = 10 ** 6
    assert np.isnan(trainer.train(1).loss).all()

def test_reward_scale_applies_to_the_experiences_only(trainer):
    trainer.scale_reward = lambda reward: reward + 0.5
    stats = trainer.play_episode()
    rewards = [experience.reward for experience in trainer.agent.replay_buffer]
    assert all(reward % 1 == 0.5 for reward in rewards)
    assert sum(rewards) - 0.5 * len(rewards) == stats.total_reward
