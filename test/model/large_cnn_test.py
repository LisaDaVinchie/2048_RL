"""Tests of the convolutional model with parallel kernels"""

import pytest
import torch as th

from model.large_cnn import LargeCNN

@pytest.fixture(name="model")
def fixture_model(write_params):
    """Model configured by its own section of the parameters file"""
    return LargeCNN(write_params({
        "Large_CNN": {"middle_channels": [128, 128, 128, 128], "kernel_sizes": [1, 3, 5, 7]},
        "agent": {"action_size": 4, "grid_size": 4, "n_channels": 12},
        "training": {"representation_kind": "one_hot"}
    }))

def test_model_initialization(model):
    assert (model.grid_size, model.action_size, model.n_channels) == (4, 4, 12)
    assert model.middle_channels == [128, 128, 128, 128]
    assert model.kernel_sizes == [1, 3, 5, 7]

@pytest.mark.parametrize("batch_size", [1, 10])
def test_forward(model, batch_size):
    assert model(th.rand(batch_size, 12, 4, 4)).shape == (batch_size, 4)
