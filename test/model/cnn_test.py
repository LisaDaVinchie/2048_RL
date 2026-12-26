"""Tests of the convolutional model"""

import pytest
import torch as th

from model.cnn import ConvolutionalModel

from ..conftest import REPO_ROOT

@pytest.fixture(name="cnn_params_path")
def fixture_cnn_params_path(write_params):
    """Parameters file configuring only this model"""
    return write_params({
        "CNN_model": {
            "middle_channels": [64, 64, 64, 128],
            "kernel_sizes": [3, 4, 3],
            "padding": [1, 1, 1]
        },
        "agent": {"action_size": 4, "grid_size": 4, "n_channels": 12}
    })

@pytest.fixture(name="grids")
def fixture_grids():
    """Ten grids, each filled with one tile value"""
    values = th.tensor([0] + [2 ** i for i in range(1, 10)], dtype=th.float32)
    return values.view(-1, 1, 1, 1).expand(-1, 1, 4, 4)

def test_model_initialization(cnn_params_path):
    model = ConvolutionalModel(cnn_params_path)
    assert (model.grid_size, model.action_size, model.n_channels) == (4, 4, 12)
    assert model.middle_channels == [64, 64, 64, 128]
    assert model.kernel_sizes == [3, 4, 3]
    assert model.padding == [1, 1, 1]

def test_forward_pass(cnn_params_path, grids):
    assert ConvolutionalModel(cnn_params_path)(grids).shape == (10, 4)

def test_invalid_kernel_size(cnn_params_path):
    with pytest.raises(ValueError):
        ConvolutionalModel(cnn_params_path, kernel_sizes=(10, 10, 10))

def test_number_of_layers_follows_the_config(cnn_params_path, grids):
    model = ConvolutionalModel(
        cnn_params_path, middle_channels=(8, 6, 10), kernel_sizes=(3, 3), padding=(1, 1)
    )
    assert model.conv_block.n_layers == 2
    assert model(grids).shape == (10, 4)

def test_loads_the_published_weights():
    """Weights saved before the convolutions were grouped in a block must still load"""
    weights = th.load(REPO_ROOT / "data/weights/weights_171.pth", map_location="cpu")
    model = ConvolutionalModel(REPO_ROOT / "config/params.json")
    model.load_state_dict(weights)
    assert th.equal(model.conv_block.conv2.weight, weights["conv2.weight"])
    # What the model saves now can be loaded back
    ConvolutionalModel(REPO_ROOT / "config/params.json").load_state_dict(model.state_dict())
