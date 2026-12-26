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
    state, action, _, next_state, done = trainer.agent.replay_buffer[0]
    assert state.shape == next_state.shape == (12, 4, 4)
    assert action in range(4)
    assert not done

def test_only_the_last_move_is_terminal(trainer):
    trainer.play_episode()
    dones = [experience[4] for experience in trainer.agent.replay_buffer]
    assert dones == [False] * (len(dones) - 1) + [True]
    # The move that ends the game changed the grid, so it has no penalty
    state, _, reward, next_state, _ = trainer.agent.replay_buffer[-1]
    assert not np.array_equal(state, next_state)
    assert reward >= 0

def test_useless_moves_are_penalised(trainer):
    stats = trainer.play_episode()
    useless = [e for e in trainer.agent.replay_buffer if np.array_equal(e[0], e[3]) and not e[4]]
    assert len(useless) == stats.useless_moves
    assert all(experience[2] == -7 for experience in useless)

def test_train_records_every_episode(trainer):
    history = trainer.train(3)
    assert all(len(values) == 3 for values in vars(history).values())
    assert history.epsilon == pytest.approx([0.81, 0.729, 0.6561])
    assert np.isfinite(history.loss).all()

def test_loss_is_nan_until_the_buffer_holds_a_batch(trainer):
    trainer.agent.batch_size = 10 ** 6
    assert np.isnan(trainer.train(1).loss).all()
