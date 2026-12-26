"""Tests of the command lines that train the agent and plot the results"""

import json

import pytest

from model.factory import build_model
from training import plot_results, train_agent
from utils.read_results import read_data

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

def test_plot_without_results(paths_file):
    with pytest.raises(FileNotFoundError):
        plot_results.main(["--paths", str(paths_file)])

def test_model_follows_model_kind(params_path):
    trainer = train_agent.build_trainer(params_path)
    assert isinstance(trainer.agent.model, type(build_model(params_path, "cnn")))
