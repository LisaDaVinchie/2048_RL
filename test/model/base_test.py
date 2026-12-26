"""Tests of the contract all the models follow"""

import pytest
import torch as th

from model.base import BaseModel
from model.factory import MODELS, build_model

from ..conftest import REPO_ROOT

all_kinds = pytest.mark.parametrize("kind", sorted(MODELS))

def test_base_model_is_abstract(params_path):
    with pytest.raises(TypeError):
        BaseModel(params_path)  # pylint: disable=abstract-class-instantiated

def test_build_model_rejects_unknown_kind(params_path):
    with pytest.raises(ValueError):
        build_model(params_path, "unknown")

@all_kinds
def test_inherits_from_base(params_path, kind):
    assert isinstance(build_model(params_path, kind), BaseModel)

@pytest.mark.parametrize("kind, expected", [
    ("cnn", [8, 8, 8, 16]), ("large_cnn", [16, 16, 16, 32]), ("linear", [24, 20, 28])
])
def test_reads_its_own_config_section(params_path, kind, expected):
    assert build_model(params_path, kind).middle_channels == expected

@all_kinds
def test_defaults_when_config_is_empty(write_params, kind):
    model = build_model(write_params({}), kind)
    assert (model.grid_size, model.action_size, model.n_channels) == (4, 4, 11)
    assert model.representation_kind == "log2"
    assert model(th.zeros(2, 1, 4, 4)).shape == (2, 4)

@all_kinds
def test_arguments_override_the_config(params_path, kind):
    model = MODELS[kind](params_path, action_size=3, representation_kind="log2")
    assert model.representation_kind == "log2"
    assert model(th.zeros(2, 1, 4, 4)).shape == (2, 3)

@all_kinds
def test_every_parameter_is_trained(params_path, kind):
    model = build_model(params_path, kind)
    model(th.rand(4, 12, 4, 4)).pow(2).sum().backward()
    assert all(p.grad is not None for p in model.parameters())

@all_kinds
def test_deterministic_in_eval_mode(params_path, kind):
    model = build_model(params_path, kind).eval()
    x = th.rand(4, 12, 4, 4)
    assert th.equal(model(x), model(x))

@pytest.mark.parametrize("kind, middle_channels, layers", [
    ("linear", [8], ["fc1", "fc2"]),
    ("linear", [8, 6, 5, 7], ["fc1", "fc2", "fc3", "fc4", "fc5"]),
    ("large_cnn", [8, 10], ["conv1", "dense1", "dense2"]),
    ("large_cnn", [8, 4, 12, 4, 10], ["conv1", "conv2", "conv3", "conv4", "dense1", "dense2"]),
])
def test_number_of_layers_follows_middle_channels(params_path, kind, middle_channels, layers):
    model = MODELS[kind](params_path, middle_channels=middle_channels)
    assert list(dict.fromkeys(name.split(".")[0] for name in model.state_dict())) == layers
    assert model(th.rand(2, 12, 4, 4)).shape == (2, 4)

@pytest.mark.parametrize("kind, middle_channels", [
    ("linear", []), ("cnn", [8]), ("large_cnn", [8])
])
def test_too_few_middle_channels_are_rejected(params_path, kind, middle_channels):
    with pytest.raises(ValueError, match="at least"):
        MODELS[kind](params_path, middle_channels=middle_channels)

@pytest.mark.parametrize("kind, shapes", [
    ("linear", {"fc1": (1024, 192), "fc2": (1024, 1024), "fc3": (1024, 1024), "fc4": (4, 1024)}),
    ("large_cnn", {
        "conv1.convs.0": (128, 12, 1, 1), "conv2.convs.1": (128, 512, 2, 2),
        "conv3.convs.3": (128, 512, 4, 4), "dense1": (256, 8192), "dense2": (4, 256)
    }),
])
def test_layers_of_the_project_config(kind, shapes):
    weights = build_model(REPO_ROOT / "config/params.json", kind).state_dict()
    assert {name: tuple(weights[f"{name}.weight"].shape) for name in shapes} == shapes
