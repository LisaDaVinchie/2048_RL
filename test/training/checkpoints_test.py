"""Tests of the checkpoints saved during a training"""

import pytest
import torch as th

from training.checkpoints import Checkpointer
from training.train_agent import build_trainer

@pytest.fixture(name="weights")
def fixture_weights():
    """Stand-in for the weights of an agent"""
    return {"value": "initial"}

@pytest.fixture(name="checkpointer")
def fixture_checkpointer(tmp_path, weights):
    """Checkpointer writing the stand-in weights every 2 episodes"""
    return Checkpointer(tmp_path / "checkpoints", lambda p: p.write_text(weights["value"]), 2)

def test_weights_are_saved_every_n_episodes(checkpointer, weights):
    for episode in range(1, 6):
        weights["value"] = f"after {episode}"
        checkpointer.after_learning(episode)
    assert {path.name for path in checkpointer.folder.iterdir()} == {
        "episode_0002.pth", "episode_0004.pth", "last.pth"
    }
    assert checkpointer.periodic(2).read_text() == "after 2"
    assert checkpointer.last.read_text() == "after 4"

    checkpointer.save_last()
    assert checkpointer.last.read_text() == "after 5"

def test_best_weights_are_the_ones_with_the_highest_score(checkpointer, weights):
    for episode, score in enumerate([-5, 30, 10, 30], start=1):
        weights["value"] = f"played {episode}"
        checkpointer.after_game(episode, score)
    assert checkpointer.best.read_text() == "played 2"
    assert (checkpointer.best_episode, checkpointer.best_score) == (2, 30)

def test_interval_must_be_positive(tmp_path):
    with pytest.raises(ValueError):
        Checkpointer(tmp_path, lambda path: None, 0)

def test_best_checkpoint_holds_the_weights_that_played(params_path, tmp_path):
    trainer = build_trainer(params_path)
    initial = {name: value.clone() for name, value in trainer.agent.model.named_parameters()}
    checkpointer = Checkpointer(tmp_path, trainer.agent.save, 1)
    trainer.train(1, checkpointer)

    best, last = th.load(checkpointer.best), th.load(checkpointer.last)
    # The only game was played before the agent learned anything
    assert all(th.equal(best[name], value) for name, value in initial.items())
    assert not all(th.equal(last[name], value) for name, value in initial.items())
