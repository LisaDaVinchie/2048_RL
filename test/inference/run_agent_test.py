"""Tests of the command line that plays with a trained agent"""

import pytest
import torch as th

from inference.run_agent import main
from model.factory import build_model

@pytest.fixture(name="weights_path")
def fixture_weights_path(params_path, tmp_path):
    """Weights of an untrained model"""
    path = tmp_path / "weights.pth"
    th.save(build_model(params_path, "cnn").state_dict(), path)
    return path

def test_main_prints_agent_and_baseline(params_path, weights_path, capsys):
    main(["--params", str(params_path), "--weights", str(weights_path),
          "--n-games", "2", "--compare-random"])
    output = capsys.readouterr().out
    assert "Agent: average score" in output
    assert "Random: average score" in output

def test_main_rejects_zero_games(params_path, weights_path):
    with pytest.raises(SystemExit):
        main(["--params", str(params_path), "--weights", str(weights_path), "--n-games", "0"])
