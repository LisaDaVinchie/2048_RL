"""Fixtures shared by all the tests"""

import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

PARAMS = {
    "agent": {
        "action_size": 4,
        "grid_size": 4,
        "n_channels": 12,
        "epsilon": 0.9,
        "epsilon_decay": 0.9,
        "epsilon_min": 0.1,
        "batch_size": 8,
        "learn_iterations": 2,
        "target_update_freq": 1,
    },
    "training": {
        "n_episodes": 2,
        "learning_rate": 0.001,
        "print_every": 1,
        "checkpoint_every": 1,
        "model_kind": "cnn",
        "optimizer_kind": "adam",
        "loss_kind": "mse",
        "representation_kind": "one_hot",
        "reward_scale": "none",
    },
    "CNN_model": {
        "middle_channels": [8, 8, 8, 16],
        "kernel_sizes": [1, 3, 5],
        "padding": [1, 1, 1],
    },
    "Large_CNN": {"middle_channels": [16, 16, 16, 32], "kernel_sizes": [1, 2, 3, 4]},
    "Linear_model": {"middle_channels": [24, 20, 28]},
}

@pytest.fixture(name="write_params")
def fixture_write_params(tmp_path):
    """Write a dictionary to a parameters file and return its path"""
    def write(params: dict) -> Path:
        path = tmp_path / "params.json"
        path.write_text(json.dumps(params), encoding="utf-8")
        return path
    return write

@pytest.fixture(name="params_path")
def fixture_params_path(write_params):
    """Parameters file with a small, different configuration for each model"""
    return write_params(PARAMS)
