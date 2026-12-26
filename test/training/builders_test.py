"""Tests of the loss and optimizer builders"""

import pytest
import torch as th

from training.builders import build_loss, build_optimizer

@pytest.mark.parametrize("kind, expected", [("mse", th.nn.MSELoss), ("huber", th.nn.SmoothL1Loss)])
def test_build_loss(kind, expected):
    assert isinstance(build_loss(kind), expected)

@pytest.mark.parametrize("kind, expected", [
    ("adam", th.optim.Adam), ("sgd", th.optim.SGD), ("rmsprop", th.optim.RMSprop)
])
def test_build_optimizer(kind, expected):
    optimizer = build_optimizer(0.01, kind, th.nn.Linear(2, 2))
    assert isinstance(optimizer, expected)
    assert optimizer.param_groups[0]["lr"] == 0.01

def test_unknown_kinds_are_rejected():
    with pytest.raises(ValueError):
        build_loss("unknown")
    with pytest.raises(ValueError):
        build_optimizer(0.01, "unknown", th.nn.Linear(2, 2))
