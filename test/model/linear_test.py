"""Tests of the fully connected model"""

import pytest
import torch as th

from model.linear import LinearModel

@pytest.fixture(name="model")
def fixture_model(write_params):
    """Model configured by its own section of the parameters file"""
    return LinearModel(write_params({
        "Linear_model": {"middle_channels": [64, 64, 64]},
        "agent": {"action_size": 4, "grid_size": 4, "n_channels": 11}
    }))

def test_model_initialization(model):
    assert (model.grid_size, model.action_size, model.n_channels) == (4, 4, 11)
    assert model.middle_channels == [64, 64, 64]

def test_forward(model):
    assert model(th.zeros(1, 1, 4, 4)).shape == (1, 4)
