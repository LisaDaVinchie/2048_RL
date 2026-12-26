"""Tests of the command lines that train the agent and plot the results"""

import json

import numpy as np
import pytest

from inference.policies.agent import AgentPolicy
from model.factory import build_model
from training import plot_results, train_agent
from utils.read_results import read_data

from ..conftest import PARAMS

@pytest.fixture(name="paths_file")
def fixture_paths_file(tmp_path):
    """File with the paths written by `make config`"""
    path = tmp_path / "paths.json"
    path.write_text(json.dumps({
        "final_result_path": str(tmp_path / "results_0.txt"),
        "weights_file_path": str(tmp_path / "weights_0.pth"),
        "final_result_basename": str(tmp_path / "results"),
        "result_file_ext": ".txt",
        "figure_basename": str(tmp_path / "figure"),
        "figure_ext": ".png",
    }), encoding="utf-8")
    return path

def test_train_then_plot(params_path, paths_file, tmp_path):
    train_agent.main(["--params", str(params_path), "--paths", str(paths_file)])
    assert len(read_data(tmp_path / "results_0.txt").final_scores) == 2
    agent = train_agent.build_trainer(params_path).agent
    agent.load(tmp_path / "weights_0.pth")

    plot_results.main(["--paths", str(paths_file)])
    assert (tmp_path / "figure_0.png").stat().st_size > 0

@pytest.mark.parametrize("model_kind", ["cnn", "large_cnn", "linear"])
@pytest.mark.parametrize("representation_kind", ["raw", "log2", "one_hot"])
def test_every_model_trains_and_plays_with_every_representation(
        write_params, tmp_path, model_kind, representation_kind
    ):
    training = {
        **PARAMS["training"],
        "model_kind": model_kind,
        "representation_kind": representation_kind,
    }
    params_path = write_params({**PARAMS, "training": training})
    trainer = train_agent.build_trainer(params_path)
    assert np.isfinite(trainer.train(1).loss).all()

    trainer.agent.save(tmp_path / "weights.pth")
    policy = AgentPolicy.from_files(params_path, tmp_path / "weights.pth")
    assert policy.choose_action(trainer.game_env.reset()) in range(4)

def test_plot_without_results(paths_file):
    with pytest.raises(FileNotFoundError):
        plot_results.main(["--paths", str(paths_file)])

def test_model_follows_model_kind(params_path):
    trainer = train_agent.build_trainer(params_path)
    assert isinstance(trainer.agent.model, type(build_model(params_path, "cnn")))
